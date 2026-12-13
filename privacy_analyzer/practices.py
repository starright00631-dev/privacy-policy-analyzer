"""Candidate retrieval from the original policy text. No external model calls."""
import hashlib
import re


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Match the practice, then assess the language around that specific occurrence.
# Keep separate topics for different controls and different uses of information.
PATTERNS = {
    "model_training": r"\b(?:train(?:s|ed|ing)?|fine[- ]tun\w*)\b.{0,85}?\b(?:models?|machine learning|AI systems?)\b|\bmodel training\b|训练.{0,20}模型",
    "model_improvement": r"\b(?:model improvement|(?:improve|develop|enhance)\b.{0,40}?\b(?:models?|responses from My AI))\b",
    "sale": r"\b(?:sell(?:s|ing)?|sold|sale of)\b(?!\s+(?:or transfer |of )?(?:all|part|our business|assets|furniture)\b).{0,80}?\b(?:personal (?:data|information)|your (?:data|information)|consumer (?:data|information))\b|\bpersonal (?:data|information) (?:is |are |may be |be )?sold\b",
    "sharing": r"\b(?:shar(?:e[ds]?|ing)|disclos(?:e[ds]?|ing)|provid(?:e[ds]?|ing)|transfer(?:s|red|ring)?)\b.{0,115}?\b(?:with|to)\s+(?:our |select |certain |other |trusted |the following |third.party )*(?:third parties|affiliates|subsidiaries|partners|vendors|contractors|service providers|advertisers|advertising partners|marketing partners|data brokers|business partners|law enforcement|authorities)\b",
    "non_user": r"\b(?:non.users?|not a user|(?:do not|don['’]t) have (?:an?|a \w+) account|without an account)\b|非会员|非用户",
    "control_limits": r"\b(?:even if you opt.out|opt.out again|opt.out only applies|(?:opt.out|GPC|withdraw).{0,95}(?:still|continue to|only to|will not affect|does not apply|manual choice)|conflict between the GPC|opted.out by default)\b",
    "minors": r"\b(?:children under|parental consent|age verification|age estimation|under (?:the age of )?(?:13|16|18)\b|child(?:ren)?['’]s (?:data|privacy|information))|未成年人",
    "external_sources": r"\b(?:advertisers|partners|vendors|data brokers|third parties)\b.{0,65}?\b(?:provide|send|give|share) (?:us|with us|information|data)\b|\b(?:collect|receive|obtain|acquire|purchase|get)\w*\b.{0,90}?\bfrom (?:our |other |trusted )?(?:third.part(?:y|ies)|public|advertisers|partners|data brokers|external|commercial|business partners|other companies)\b",
    "targeted_ads": r"\b(?:(?:targeted|personalised|personalized|interest.based|behavio[u]?ral|tailored) (?:online |\w+ )?(?:ads|advertising|advertisements)|cross.context(?:ual)? behavio[u]?ral advertising)\b|个性化广告|定向广告",
    "profiling": r"\b(?:profiling|automated (?:individual )?decision[s-]?(?: making)?|inferences? (?:about|drawn|we make)|infer(?:red)? (?:your|the)|creditworthiness)\b|自动化决策",
    "biometrics": r"\b(?:biometric (?:personal )?(?:data|information|identifiers?)|facial (?:recognition|age estimation)|voiceprints?|faceprints?|face geometry)\b|生物识别",
    "location": r"\b(?:precise (?:geographic |geo)?location|geolocation|GPS|location (?:data|information|services))\b|精确位置",
    "retention": r"\b(?:expir(?:e[ds]?|ation)|retain(?:ed|ing|s)?|retention|keep(?:ing|s)?|kept|stor(?:e|ed|ing|es)|maintain(?:ed|s)?)\b.{0,175}?\b(?:as (?:long as|necessary|needed)|indefinitely|duration of|longer than necessary|until|[0-9]+ (?:additional )?(?:hours?|days?|months?|weeks?|years?)|for the period)\b|保留.{0,30}(?:期限|必要|天|年)",
    "deletion": r"\b(?:delet(?:e[ds]?|ion|ing)|eras(?:e[ds]?|ure)|remov(?:e[ds]?|al)|purge[ds]?)\b.{0,75}?\b(?:accounts?|personal (?:information|data)|your (?:information|data)|conversations?|from our systems|backups?|within|after|unless|except|[0-9]+ (?:hours?|days?|weeks?|months?|years?))\b|\b(?:data|information|chats?|conversations?)\b.{0,45}?\b(?:deleted|erased|purged)\b|删除.{0,10}(?:信息|数据|帐号|账号)",
    "retention_exception": r"\b(?:retain\w*|kept|keep|delet\w*|backup copies)\b.{0,145}?\b(?:legal|safety|compliance|fraud|disputes?|litigation|unless|except|backups?|required by law|regulatory)\b",
    "gpc": r"\b(?:global privacy controls?|GPC)\b",
    "dnt": r'\b(?:do.not.track(?=[”"’ ]{0,3}(?:signals?|mechanism|requests?|preferences?|settings?|headers?|\(DNT))|DNT)\b',
    "opt_out": r"\b(?:opt(?:ing|ed)?[ -]out|unsubscribe|withdraw (?:your )?consent|object to (?:our |the )?processing)\b|撤回.{0,5}同意|拒绝接收",
    "verification": r"\b(?:verify your identity|proof of identity|identity verification|authorized agent|appeal (?:our|a|the) (?:denial|decision|response))\b",
    "transfer": r"\b(?:transfer\w*|process\w*|stor\w*|access\w*)\b.{0,105}?\b(?:outside (?:of )?(?:your|the)|other countries|globally|overseas|abroad|internationally|countries (?:other|including))\b|\b(?:cross.border|international) (?:data )?transfers?\b|跨境|境外",
    "transfer_safeguard": r"\b(?:standard contractual clauses|adequacy decision|data privacy framework|binding corporate rules)\b|标准合同条款",
    "authority_access": r"\b(?:disclos\w*|shar\w*|provid\w*|respond\w*|requests?)\b.{0,130}?\b(?:government (?:authorities|agencies)|law enforcement|subpoenas?|court orders?|legal process)\b|执法机构",
    "business_transfer": r"\b(?:merger|acquisition|bankruptcy|business transfer|sale of assets|sell or transfer all|change of (?:corporate )?control)\b",
    "deidentification": r"\b(?:de[- ]?identif\w*|anonymi[sz]\w*|pseudonym\w*|aggregated (?:data|information)|re[- ]?identif\w*)\b|去标识化|匿名化",
    "scope_exclusion": r"\b(?:does not (?:apply to|cover)|excluded from|governed by (?:the |our |a |your )?(?:customer|enterprise|separate|other))\b",
}
RULES = {key: re.compile(pattern, re.I) for key, pattern in PATTERNS.items()}

CONTEXT = {
    "data_terms": r"inputs?|outputs?|prompts?|conversations?|messages?|content|chat history|email service information|Google Apps content|location|biometric (?:personal )?(?:data|information)|IP address(?:es)?|cookies?|device identifiers?|(?:hashed )?email address(?:es)?|phone numbers?|financial information|credit reports?|publicly available (?:data|information)|sensitive personal (?:data|information)|pseudonymous data|个人数据",
    "party_terms": r"service providers?|vendors?|advertising partners?|advertisers?|marketing partners?|affiliates?|contractors?|business partners?|law enforcement|data brokers?|credit bureaus?|third parties|processors?|partners?",
    "purpose_terms": r"targeted advertising|marketing|personalization|analytics|security|fraud prevention|research|legal obligations|safety|model training|improve (?:our |the )?(?:services|models)|advertising measurement|训练",
    "scope_terms": r"enterprise(?: users?)?|trial users?|researchers|API|children|minors|under (?:the age of )?\d+|California|EEA|UK|European Union|United States|US state|Temporary Chats?|Private Chat|current browser|Google OAuth|customer agreements?|指定国家",
    "control_terms": r"account settings|privacy settings|browser settings|device settings|privacy choices|opt[- ]out|unsubscribe|withdraw|consent|permission|global privacy controls?|GPC|do not track|DNT",
    "qualifiers": r"except(?:ion)?|unless|even if|subject to|provided that|where required|if you|depending on|only if|as permitted|as required|generally|up to|no longer than|in the preceding|in the past|as long as|as necessary|knowingly|monetary consideration|where applicable",
}
TERMS = {k: re.compile(r"(?<![a-z])(?:" + v + r")(?![a-z])", re.I) for k, v in CONTEXT.items()}
BOUNDARY = re.compile(
    r"(?<!\bU\.S\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])[”’\"]?\s+|(?<=[。！？；;])\s*|"
    r"\s+(?=(?:(?:but |yet )(?:we |they |our |may |do |will |can |shall )|and (?:we |they )))|\n+",
    re.I,
)
DURATION = re.compile(
    r"\b(?P<limit>no longer than |at least |up to |within |after |approximately |for |generally )?"
    r"(?P<number>\d+(?:\.\d+)?)\s+(?P<extra>additional |business )?"
    r"(?P<unit>hours?|days?|weeks?|months?|years?)\b", re.I,
)
ACTION = re.compile(
    r"\b(?:(?P<delete>delet(?:e[ds]?|ion|ing)|eras(?:e[ds]?|ure)|purge[ds]?|remov(?:e[ds]?|al))|"
    r"(?P<expire>expir(?:e[ds]?|ation))|(?P<retain>retain(?:s|ed|ing)?|retention|keep|kept|stor(?:e[ds]?|age|ing)|maintain(?:s|ed)?))\b", re.I,
)


def segments(text):
    """Return disjoint, trimmed offsets into full_text, including short clauses."""
    start = 0
    for end in [m.end() for m in BOUNDARY.finditer(text)] + [len(text)]:
        part = text[start:end]
        if part.strip():
            yield start + len(part) - len(part.lstrip()), start + len(part.rstrip())
        start = end


def terms(quote):
    return {key: " | ".join(dict.fromkeys(m[0].lower() for m in rx.finditer(quote)))
            for key, rx in TERMS.items()}


def stance(topic, quote, match):
    """Local cues only. A reference, a right and a denial are distinct."""
    before = quote[:match.start()].lower().replace("’", "'")[-140:]
    after = quote[match.end():].lower()[:110]
    if quote.endswith(("?", "？")) or len(quote) > 800:
        return "review"
    if topic in {"scope_exclusion", "control_limits"}:
        return "limitation"
    if re.search(r"do not (?:sell|share) (?:or share )?my|^see our|^to learn more|"
                 r"^for more information|^the categories of third parties|categories of third parties to whom|"
                 r"more information about how|model training privacy notice|"
                 r"^disclosure and sale of|^your browser settings|^for information about", quote, re.I):
        return "reference"
    if re.search(r"no (?:actual )?knowledge|not (?:have|know).{0,15}knowledge", before):
        return "knowledge_qualified"
    denied = re.search(
        r"\b(?:never|(?:do|does|did|will|shall|can|may|is|are|have|has) not|don\x27t|doesn\x27t|won\x27t|cannot|nor do we|excluding)\b(?! only).{0,100}$|不会.{0,16}$",
        before,
    )
    if topic == "model_training" and before.endswith("excluding "):
        return "limitation"
    if denied or re.search(r"^.{0,12}\b(?:is|are|will) not (?:used|permitted|supported|honored)", after):
        return "qualified_denial" if re.search(r"except|unless|knowingly|under (?:the age of )?\d+|monetary|traditional sense|only if|where restricted|as defined|as that term|for any commercial", quote, re.I) else "denial"
    if re.search(r"please (?:see|read)|how (?:we|to)", before, re.I):
        return "reference"
    if topic == "model_improvement" and "even if" in before and "opt" in before:
        return "limitation"
    if topic in {"opt_out", "verification"} or re.search(r"\b(?:opt[ -]out|object to|choose whether|right to|request to)\b", before):
        return "control"
    if re.search(r"\b(?:may|might|could|if|unless|depending|where required|subject to|generally|when you|can)\b|可能|如果", quote, re.I):
        return "conditional"
    if re.search(r"\b(?:we|our company|the company|shall|will|is used|are used|is collected|are collected|honors?|recognize|treats qualifying|provide us with|trains?|retains?|collects?|discloses?)\b|我们", quote, re.I):
        return "statement"
    return "reference"


def windows(quote):
    """Attach a duration to a nearby lifecycle verb, excluding lookbacks and SLAs."""
    actions = list(ACTION.finditer(quote))
    for m in DURATION.finditer(quote):
        if not actions:
            continue
        left = quote[max(0, m.start()-80):m.start()]
        right = quote[m.end():m.end()+40]
        if (re.search(r"\b(?:past|previous|last|prior|preceding|under|aged?)\s*$|\b(?:respond|response|reply|appeal)\w*.{0,65}$", left, re.I)
                or re.match(r"\s+(?:old|of age|ago|before publication)\b", right, re.I)):
            continue
        preceding = [a for a in actions if a.end() <= m.start()]
        verb = preceding[-1] if preceding else actions[0]
        if not preceding and re.search(r"before|after", m[0], re.I) and DURATION.search(quote[verb.end():]):
            continue  # transition into a second storage stage
        if abs(verb.start()-m.start()) > 210:
            continue
        yield dict(action=verb.lastgroup, verb=verb[0], expression=m[0],
                   value=m["number"], unit=m["unit"].lower().rstrip("s"),
                   modifier=(m["limit"] or "").strip().lower(),
                   subtype=(m["extra"] or "").strip().lower(), offset=m.start())
