"""Resolve a reported common-equity share basis from SEC inline XBRL.

Class counts, listings and economic rights are separate inputs. No issuer- or
ticker-specific conversion ratios are assumed.
"""

import re
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from bs4 import BeautifulSoup


def normalize(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def _local(name):
    return str(name).split(":")[-1].lower()


def _text(node):
    return " ".join(node.get_text(" ", strip=True).split())


def _tags(node, name):
    return node.find_all(lambda tag: _local(tag.name) == name)


def _label(member):
    if not member:
        return "Common Stock"
    # Preserve the distinction between unlettered common stock and named classes.
    name = member.split(":")[-1]
    match = re.search(
        r"class([A-Z0-9]+?)(?=Common|Capital|Ordinary|Voting|NonVoting|Stock|Shares|Member|$)",
        name, flags=re.IGNORECASE,
    )
    if match:
        return f"Class {match[1].upper()}"
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", re.sub(r"Member$", "", name))


def _title_label(title):
    match = re.search(r"\bclass\s+([A-Z0-9]+)\b", title, re.I)
    return f"Class {match[1].upper()}" if match else "Common Stock"


def _security_type(title):
    text = title.lower()
    if re.search(r"\b(?:preferred|preference|depositary|depository|adr|ads|warrants?|units?)\b", text):
        return "other"
    if re.search(r"\b(?:notes?|bonds?|debentures?)\b", text):
        return "debt"
    if re.search(r"\b(?:common|ordinary|capital) (?:stock|shares?)\b", text):
        return "common"
    return "unknown"


def _filings(submissions):
    recent = submissions.get("filings", {}).get("recent", {})
    fields = ("form", "reportDate", "filingDate", "accessionNumber", "primaryDocument")
    try:
        filings = [
            (date.fromisoformat(report), date.fromisoformat(filed), form, acc, doc)
            for form, report, filed, acc, doc in zip(
                *(recent[field] for field in fields), strict=True
            )
            if form in {"10-K", "10-Q", "10-K/A", "10-Q/A"}
        ]
        if not filings or any(filed < report for report, filed, *_ in filings):
            raise ValueError("Invalid filing metadata.")
        return sorted(filings, reverse=True)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("No verifiable recent SEC annual or quarterly report.") from error


def _integer(fact, units):
    if fact.get("xsi:nil") in {"true", "1"}:
        raise ValueError("Nil outstanding share count.")
    if units.get(fact.get("unitref")) != "shares":
        raise ValueError("Outstanding share fact is not measured in shares.")
    # Inline XBRL nonFraction values use a transformation and scale, not a
    # unit suffix such as 'millions'. Unsupported transformations fail closed.
    fmt = _local(fact.get("format", "")).replace("-", "")
    raw = re.sub(r"\s", "", _text(fact))
    if "," in raw and not re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
        raise ValueError("Invalid grouping of SEC share count.")
    raw = raw.replace(",", "")
    if fmt in {"zerodash", "numdash", "fixedzero"} and raw in {"-", "—", "–", "", "zero", "Zero"}:
        raw = "0"
    # SEC numwordsen explicitly maps "no", "none" and "zero" to 0.
    # Do not interpret unknown number words or missing observations as zero.
    if fmt == "numwordsen":
        if _text(fact).casefold() not in {"no", "none", "zero"}:
            raise ValueError("Unsupported SEC word-form share count.")
        raw = "0"
    if not re.fullmatch(r"\d+(?:\.\d+)?", raw) or fact.get("sign") == "-":
        raise ValueError("Invalid outstanding share count.")
    if fmt and fmt not in {"numdotdecimal", "numdotdecimalin", "numdotdecimalus",
                           "numcommadot", "zerodash", "numdash", "fixedzero", "numdotdecimalapos",
                           "numwordsen"}:
        raise ValueError("Unsupported SEC share count transformation.")
    try:
        scale = int(fact.get("scale", "0"))
        if not 0 <= scale <= 12:
            raise ValueError("Invalid share count scale.")
        value = Decimal(raw) * 10**scale
        if value != value.to_integral_value() or not 0 <= value <= 10**15:
            raise ValueError("Invalid outstanding share count.")
        return int(value)
    except (InvalidOperation, OverflowError) as error:
        raise ValueError("Invalid outstanding share count.") from error



_PREFERRED_ERROR = (
    "Outstanding or listed preferred equity requires verifiable share quantities "
    "and market prices before common-share DCF can be calculated."
)


def _preferred_fact(fact, units):
    count = _integer(fact, units)
    decimals = str(fact.get("decimals", "INF")).upper()
    try:
        # XBRL negative decimals indicate rounding to a power of ten.
        precision = 0 if decimals == "INF" else max(0, -int(decimals))
    except ValueError as error:
        raise ValueError(_PREFERRED_ERROR) from error
    if precision > 12:
        raise ValueError(_PREFERRED_ERROR)
    return {
        "count": count, "tolerance": 10**precision / 2 if precision else 0,
        "outstanding": _local(fact.get("name")) == "preferredstocksharesoutstanding",
    }


def _preferred_ratio(title):
    """Number of quoted units per actual preferred share."""
    if not re.search(r"\bdepositary shares?\b", title, re.I):
        if re.search(r"\b(?:depositary|depository|adr|ads|units?)\b", title, re.I):
            raise ValueError(_PREFERRED_ERROR)
        return 1
    match = re.search(
        r"\b1\s*/\s*([1-9]\d*)\s*(?:st|nd|rd|th)?\s+(?:fractional\s+)?"
        r"interest\s+in\s+a\s+share\s+of\b", title, re.I,
    )
    if not match or int(match[1]) > 10000:
        raise ValueError(_PREFERRED_ERROR)
    return int(match[1])


def _preferred_claims(facts, titles, symbols, text, report):
    """Resolve quoted preferred claims only when their unit quantities reconcile.

    A single listed class can use reported outstanding shares. For several
    depositary series, support explicit aggregate issuance and equal allocation
    corroborated by the current outstanding-share disclosure. Use the reported
    precision rather than substituting an issue price or a book value.
    """
    classes = []
    for member, values in titles.items():
        preferred = [title for title in values
                     if re.search(r"\b(?:preferred|preference)\b", title, re.I)]
        if not preferred:
            continue
        listed = symbols.get(member, set())
        if len(values) != 1 or len(listed) != 1:
            raise ValueError(_PREFERRED_ERROR)
        title = preferred[0]
        series = re.search(r"\bseries\s+([A-Z0-9]+)\b", title, re.I)
        classes.append({
            "symbol": next(iter(listed)),
            "member": member,
            "title": title,
            "series": series[1].upper() if series else None,
            "quoted_units_per_preferred": _preferred_ratio(title),
        })
    if not classes or len({c["symbol"] for c in classes}) != len(classes):
        raise ValueError(_PREFERRED_ERROR)
    # An issuance count by itself is not a current outstanding count.
    if not facts or not any(f["outstanding"] and f["count"] > 0 for f in facts):
        raise ValueError(_PREFERRED_ERROR)

    def reconciles(total):
        return all(f["count"] > 0 and
                   abs(f["count"] - total) <= f["tolerance"]
                   for f in facts)

    if len(classes) == 1:
        # If both issued and outstanding disagree, this limited resolver
        # deliberately withholds the estimate rather than assuming no treasury shares.
        # A consolidated count alone cannot show that every preferred share
        # belongs to the publicly traded series.
        member = classes[0]["member"]
        candidates = sorted((f for f in facts if f["outstanding"]
                             and member and f.get("member") == member),
                            key=lambda f: f["tolerance"])
        if not candidates or any(f.get("member") not in {"", member} for f in facts):
            raise ValueError(_PREFERRED_ERROR)
        total = candidates[0]["count"]
        if not reconciles(total):
            raise ValueError(_PREFERRED_ERROR)
        classes[0]["quoted_units"] = total * classes[0]["quoted_units_per_preferred"]
        evidence = "Current reported outstanding preferred share count and SEC listing title."
    else:
        # Require explicit equal allocation on the CURRENT balance sheet, not
        # solely an historical issuance split. The issue quantity may be more
        # precise than the rounded aggregate preferred count.
        if (any(not c["series"] or c["quoted_units_per_preferred"] == 1 for c in classes)
                or len({c["series"] for c in classes}) != len(classes)
                or len({c["quoted_units_per_preferred"] for c in classes}) != 1
                or not re.search(
                    r"\b(?:issued and outstanding|outstanding and issued)\s+"
                    r"allocated equally between each series\b", text, re.I)):
            raise ValueError(_PREFERRED_ERROR)
        candidates = {}
        for match in re.finditer(
            r"\bissued\s+(?:an aggregate (?:amount|number) of\s+)?"
            r"([\d,]+(?:\.\d+)?)\s*(million|billion|thousand)?\s+"
            r"((?:Series\s+[A-Z0-9]+(?:\s*,\s*|\s+and\s+|\s*,\s*and\s+)?)+)"
            r"\s+depositary shares\s*,\s*representing\b",
            text, re.I,
        ):
            series = {v.upper() for v in re.findall(r"\bseries\s+([A-Z0-9]+)\b", match[3], re.I)}
            if series != {c["series"] for c in classes}:
                continue
            factor = {"thousand": 1000, "million": 10**6, "billion": 10**9}.get(
                (match[2] or "").lower(), 1)
            quantity = Decimal(match[1].replace(",", "")) * factor
            if quantity > 0 and quantity == quantity.to_integral_value():
                candidates[int(quantity)] = match.group()
        if len(candidates) != 1:
            raise ValueError(_PREFERRED_ERROR)
        quantity, evidence = next(iter(candidates.items()))
        divisor = len(classes) * classes[0]["quoted_units_per_preferred"]
        if quantity % divisor or not reconciles(quantity // classes[0]["quoted_units_per_preferred"]):
            raise ValueError(_PREFERRED_ERROR)
        for claim in classes:
            claim["quoted_units"] = quantity // len(classes)
        evidence += " Current preferred shares are reported issued and outstanding, allocated equally across series."
    for claim in classes:
        claim.pop("member")
        claim["quantity_date"] = report.isoformat()
        claim["quantity_basis"] = evidence
    return sorted(classes, key=lambda claim: claim["symbol"])

def _read_filing(cik, filing, download):
    report, filed, form, accession, document = filing
    url, html = download(cik, accession, document)
    soup = BeautifulSoup(html, "html.parser")
    contexts = {}
    issuer_dates = {}
    for context in _tags(soup, "context"):
        identifier = _tags(context, "identifier")
        instant = _tags(context, "instant")
        if not identifier or not _text(identifier[0]).isdigit():
            continue
        if _text(identifier[0]).zfill(10) != cik:
            continue
        observed = None
        if instant:
            try:
                observed = date.fromisoformat(_text(instant[0]))
            except ValueError:
                continue
        issuer_dates[context.get("id")] = observed
        members = _tags(context, "explicitmember")
        # DEI cover facts can be class-dimensional or undimensioned.
        # Do not silently drop facts with other dimensions.
        if _tags(context, "typedmember") or len(members) > 1:
            continue
        if members and _local(members[0].get("dimension", "")) != "statementclassofstockaxis":
            continue
        contexts[context.get("id")] = (_text(members[0]) if members else "", observed)
    units = {}
    for unit in _tags(soup, "unit"):
        measure = _tags(unit, "measure")
        if len(measure) == 1 and not _tags(unit, "divide"):
            units[unit.get("id")] = _local(_text(measure[0]))

    facts = _tags(soup, "nonfraction") + _tags(soup, "nonnumeric")
    counts = defaultdict(set)
    titles = defaultdict(set)
    symbols = defaultdict(set)
    preferred = []
    balance_classes = set()
    for fact in facts:
        concept = str(fact.get("name", "")).lower()
        context_id = fact.get("contextref")
        if (concept in {"us-gaap:preferredstocksharesoutstanding",
                        "us-gaap:preferredstocksharesissued"}
                and issuer_dates.get(context_id) == report):
            preferred.append({
                **_preferred_fact(fact, units),
                "member": contexts.get(context_id, (None, None))[0],
            })
        ctx = contexts.get(context_id)
        if ctx is None:
            # Missing/unsupported context for a cover share fact is material.
            if concept == "dei:entitycommonstocksharesoutstanding":
                raise ValueError("Unsupported SEC cover share-count context.")
            continue
        member, observed = ctx
        if concept == "dei:entitycommonstocksharesoutstanding":
            if observed is None or not report <= observed <= filed:
                raise ValueError("SEC cover share count date does not match the filing.")
            counts[(member, observed)].add(_integer(fact, units))
        elif concept == "dei:security12btitle":
            titles[member].add(_text(fact))
        elif concept == "dei:tradingsymbol":
            symbols[member].add(normalize(_text(fact)))
        elif (concept == "us-gaap:commonstocksharesoutstanding"
              and observed == report and member and _integer(fact, units) > 0):
            balance_classes.add(_label(member))
    if any(len(values) != 1 for values in counts.values()):
        raise ValueError("Conflicting SEC cover share counts.")
    dates = {observed for _, observed in counts}
    if not dates:
        raise ValueError("SEC cover share count observation date is unavailable.")
    if len(dates) != 1:
        raise ValueError("SEC common share classes require a single observation date.")
    observed = dates.pop()
    by_member = {member: next(iter(values)) for (member, _), values in counts.items()}
    class_counts = {_label(member): value for member, value in by_member.items() if member}
    if len(class_counts) != sum(bool(member) for member in by_member):
        raise ValueError("Ambiguous common share class labels in SEC filing.")
    if class_counts:
        if "" in by_member and by_member[""] != sum(class_counts.values()):
            raise ValueError("Aggregate and class-specific share counts do not reconcile.")
    else:
        class_counts = {"Common Stock": by_member.get("", 0)}
    if not any(class_counts.values()):
        raise ValueError("No positive SEC common share counts.")

    # Map listed common securities by their actual DEI title and symbol, not by
    # ticker suffix. Unlisted common classes remain in the denominator.
    mapping = {}
    classified = {}
    for member, listed in symbols.items():
        security_titles = titles.get(member, set())
        if len(security_titles) != 1:
            raise ValueError("SEC security title and ticker mapping is ambiguous.")
        title = next(iter(security_titles))
        kind = _security_type(title)
        for symbol in listed:
            if symbol in classified and classified[symbol] != kind:
                raise ValueError("Conflicting SEC security classification.")
            classified[symbol] = kind
        if kind != "common":
            continue
        label = _label(member) if member in by_member and member else _title_label(title)
        if label not in class_counts and len(class_counts) == 1 and "" in by_member:
            label = next(iter(class_counts))
        if label not in class_counts:
            raise ValueError("Listed common share class has no verified outstanding share count.")
        for symbol in listed:
            if symbol in mapping and mapping[symbol] != label:
                raise ValueError("Ticker identifies conflicting common share classes.")
            mapping[symbol] = label
    # Undimensioned cover count is acceptable only for a single verified
    # common class. A dimensional balance-sheet class must not be omitted.
    if balance_classes - set(class_counts):
        if not (len(balance_classes) == len(class_counts) == 1 and "" in by_member):
            raise ValueError("A reported common share class is missing from the SEC cover counts.")

    # Preferred stock is a senior equity claim, not a common share equivalent.
    # Classified DEI titles also detect listed preferred/depositary securities.
    preferred_titles = any(
        re.search(r"\b(?:preferred|preference)\b", title, re.I)
        for values in titles.values() for title in values
    )
    for tag in soup.find_all(["ix:header", "script", "style"]):
        tag.decompose()
    text = _text(soup)
    # Additional guard for newly issued mandatory convertible preferred stock.
    preferred_issuance = re.search(
        r"\bissued\s+(?:an aggregate (?:amount|of)\s+(?:of\s+)?)?"
        r"[^.;]{0,160}\b(?:mandatory convertible|cumulative) preferred stock\b",
        text, re.I,
    )
    preferred_claims = []
    if any(f["count"] for f in preferred) or preferred_titles or preferred_issuance:
        preferred_claims = _preferred_claims(preferred, titles, symbols, text, report)
    return {
        "counts": class_counts,
        "preferred_claims": preferred_claims,
        "mapping": mapping,
        "classified": classified,
        "date": observed,
        "text": text,
        "filing": {"form": form, "report_date": report.isoformat(),
                   "filing_date": filed.isoformat(), "accession_number": accession,
                   "source": url, "cik": cik},
    }


def _rights(text, counts, target):
    """Build relative economic weights only from explicit reported rights."""
    active = {label for label, count in counts.items() if count > 0}
    if active == {target}:
        return {target: Fraction(1)}, ["Single outstanding common class."]
    # A universal equality statement must explicitly cover all common classes.
    equal_all = re.search(
        r"(?:rights of (?:the )?holders of each class of (?:our |the )?"
        r"(?:common(?: and capital)? stock|ordinary shares) (?:are|is) identical"
        r"|(?:all|each) classes? of (?:common stock|ordinary shares) (?:have|has) identical rights)"
        r"\s*,?\s*except (?:with respect to|for) voting(?: rights)?\b",
        text, re.I,
    )

    def stock(label):
        if label == "Common Stock":
            return r"common stock"
        if re.fullmatch(r"Class [A-Z0-9]+", label):
            return re.escape(label) + r"(?:\s+(?:common|capital|ordinary))?\s+(?:stock|shares?)"
        return re.escape(label) + r"(?:\s+shares?)?"

    # Some filings enumerate the classes instead of stating a universal rule.
    # Require exact coverage of all active common classes.
    equal_enumerated = None
    for match in re.finditer(
        r"\brights,?\s+(?:including the liquidation and dividend rights,?\s+)?"
        r"of the holders of (?:our |the )?"
        r"((?:Class\s+[A-Z0-9]+(?:\s*,\s*|\s+and\s+|\s*,\s*and\s+)?)+)"
        r"\s+(?:common |capital )?stock\s+are identical\s*,?\s*except with respect to voting\b",
        text, re.I,
    ):
        labels = {f"Class {v.upper()}" for v in re.findall(r"\bclass\s+([A-Z0-9]+)\b", match[1], re.I)}
        if labels == active:
            equal_enumerated = match
            break
    edges = defaultdict(list)
    evidence = []
    for left in sorted(active):
        for right in sorted(active - {left}):
            a, b = stock(left), stock(right)
            # Ratio of economic (not voting) entitlements: A has 1/N of B.
            ratio_prefix = (
                rf"\b{a}\s+(?:possesses|has)\s+dividend\s+and\s+distribution"
                rf"\s+rights\s+equal\s+to\s+"
            )
            ratio_suffix = rf"\s*(?:of\s+)?(?:such\s+)?rights\s+of\s+{b}\b"
            ratios = list(re.finditer(
                ratio_prefix + rf"[^.;]{{0,80}}?\(\s*(\d[\d,]*)\s*/\s*(\d[\d,]*)\s*\)"
                + ratio_suffix, text, re.I,
            )) + list(re.finditer(
                ratio_prefix + rf"(\d[\d,]*)\s*/\s*(\d[\d,]*)" + ratio_suffix,
                text, re.I,
            ))
            multiples = list(re.finditer(
                ratio_prefix + rf"(\d[\d,]*(?:\.\d+)?)\s*(times|%)"
                + ratio_suffix, text, re.I,
            ))
            equal = re.search(
                rf"\b{a}\s+and\s+{b}\s+(?:share equally in dividends"
                rf"|(?:have|possess)\s+(?:identical|equal|the same)\s+"
                rf"(?:economic rights|dividend and distribution rights))\b"
                rf"|\b{a}\s+(?:have|has|possess(?:es)?)\s+(?:identical|equal|the same)\s+"
                rf"(?:economic rights|dividend and distribution rights)\s+as\s+{b}\b",
                text, re.I,
            )
            conversion = re.search(
                rf"\b{a}\s+(?:are |is )?convertible\s+(?:on\s+a\s+one[- ]for[- ]one\s+basis\s+into|into\s+(?:an\s+)?equivalent\s+number\s+of)\s+(?:shares\s+of\s+)?(?:our\s+)?{b}\b",
                text, re.I,
            )
            short_a = re.escape(left) if left.startswith("Class ") else a
            short_b = re.escape(right) if right.startswith("Class ") else b
            pair = rf"(?:{a}|{short_a})\s+and\s+{b}|(?:{b}|{short_b})\s+and\s+{a}"
            joint_dividends = re.search(
                rf"\b(?:{pair})\s+(?:are entitled to dividends|share equally in dividends)\b"
                rf"|\b(?:dividends?|cash dividends?)\s+on\s+(?:its|our|the)\s+(?:{pair})\b",
                text, re.I,
            )
            candidates = set()
            for ratio in ratios:
                numerator, denominator = (int(value.replace(",", "")) for value in ratio.groups())
                if not numerator or not denominator:
                    raise ValueError("Invalid economic share-class conversion ratio.")
                candidates.add(Fraction(numerator, denominator))
                evidence.append(ratio.group())
            for multiple in multiples:
                weight = Fraction(multiple[1].replace(",", ""))
                if multiple[2] == "%":
                    weight /= 100
                if weight <= 0:
                    raise ValueError("Invalid economic share-class conversion ratio.")
                candidates.add(weight)
                evidence.append(multiple.group())
            if equal:
                candidates.add(Fraction(1))
                evidence.append(equal.group())
            elif conversion and joint_dividends and not candidates:
                # A documented one-for-one conversion plus a joint dividend
                # entitlement/policy supports a going-concern distribution proxy.
                # A conversion by itself, or votes per share, is insufficient.
                candidates.add(Fraction(1))
                evidence.extend([conversion.group(), joint_dividends.group()])
            if len(candidates) > 1:
                raise ValueError("Conflicting economic rights ratios across common classes.")
            if not candidates:
                continue
            weight = candidates.pop()
            edges[left].append((right, 1 / weight))
            edges[right].append((left, weight))

    if equal_all or equal_enumerated:
        evidence.append((equal_all or equal_enumerated).group())
        for label in active - {target}:
            edges[target].append((label, Fraction(1)))
            edges[label].append((target, Fraction(1)))

    weights = {target: Fraction(1)}
    pending = [target]
    while pending:
        label = pending.pop()
        for other, multiplier in edges[label]:
            weight = weights[label] * multiplier
            if other in weights:
                if weights[other] != weight:
                    raise ValueError("Conflicting economic rights ratios across common classes.")
            else:
                weights[other] = weight
                pending.append(other)
    if set(weights) != active:
        return None, evidence
    return weights, list(dict.fromkeys(evidence))


def resolve_share_basis(ticker, cik, submissions, download):
    """Resolve all outstanding common classes to the requested class's units."""
    filings = _filings(submissions)
    current = _read_filing(cik, filings[0], download)
    ticker = normalize(ticker)
    listed = {normalize(symbol) for symbol in submissions.get("tickers", [])
              if isinstance(symbol, str) and symbol.strip()}
    if ticker not in listed or ticker not in current["mapping"]:
        raise ValueError("Requested ticker is not a verified listed common share class.")
    unknown_listings = listed - set(current["classified"])
    if unknown_listings or any(current["classified"].get(symbol) == "unknown" for symbol in listed):
        raise ValueError("SEC filing does not reconcile all listed securities with their types.")
    if len(set(current["mapping"].values())) != len(current["mapping"]):
        raise ValueError("Multiple distinct listed symbols map to the same common class; listing basis is ambiguous.")
    target = current["mapping"][ticker]
    counts = current["counts"]
    if not counts.get(target):
        raise ValueError("Requested common share class has no positive outstanding count.")
    weights, evidence = _rights(current["text"], counts, target)
    rights = current
    # Do not silently override current partial/conflicting rights evidence,
    # or explicit disclosures about an economic recapitalization.
    changed_rights = re.search(
        r"\b(?:recapitalization|amended and restated (?:certificate|charter))\b"
        r"[^.;]{0,180}\b(?:new class|economic rights|dividend rights|distribution rights)\b",
        current["text"], re.I,
    )
    if weights is None and not evidence and not changed_rights and filings[0][2] in {"10-Q", "10-Q/A"}:
        # Some quarterly filings do not repeat annual stock-rights disclosures.
        # An annual fallback is allowed only with unchanged class inventory and
        # ticker mapping, and is disclosed as historical rights evidence.
        annual = next((f for f in filings if f[2] in {"10-K", "10-K/A"}), None)
        if annual:
            old = _read_filing(cik, annual, download)
            if set(old["counts"]) == set(counts) and old["mapping"] == current["mapping"]:
                weights, evidence = _rights(old["text"], counts, target)
                rights = old
    if weights is None:
        raise ValueError(
            "Economic distribution rights for all outstanding common share classes "
            "could not be verified. Voting rights alone are not a conversion ratio."
        )
    shares = sum(counts[label] * weight for label, weight in weights.items())
    multiple = len(weights) > 1
    warnings = []
    if multiple:
        warnings.append(
            "Class-equivalent shares reflect reported economic distribution rights for a "
            "going-concern DCF (including joint dividend policy plus one-for-one conversion where "
            "applicable), not voting control, liquidity, liquidation waterfalls or "
            "future recapitalizations."
        )
    if rights is not current:
        warnings.append(
            "Economic rights evidence is from the earlier annual filing. The latest "
            "report has the same identified class inventory and listing mapping; "
            "subsequent changes to rights are not guaranteed to be captured."
        )
    return {
        "shares": float(shares),
        "shares_outstanding_date": current["date"].isoformat(),
        "share_basis": "class_equivalent" if multiple else "reported_outstanding",
        "share_target_class": target,
        "share_class_counts": counts,
        "share_class_symbols": current["mapping"],
        "share_economic_weights": {label: float(weight) for label, weight in weights.items()},
        "share_basis_filing": current["filing"],
        **({"preferred_share_claims": current["preferred_claims"]} if current["preferred_claims"] else {}),
        "share_rights_filing": rights["filing"],
        "share_rights_evidence": evidence,
        "warnings": warnings,
    }
