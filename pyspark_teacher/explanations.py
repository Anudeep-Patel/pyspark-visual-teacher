"""Deterministic multilingual explanations for existing animation events."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from .narration import CaptionCue, NarrationSegment


class ExplanationLanguage(str, Enum):
    ENGLISH = "en-US"
    TELUGU = "te-IN"
    HINDI = "hi-IN"


class ExplanationStyle(str, Enum):
    NATIVE = "native"
    CONVERSATIONAL = "conversational"
    TECHNICAL = "technical"


class ExplanationTopic(str, Enum):
    GROUP_ROWS = "group_rows"
    REMOVE_DUPLICATES = "remove_duplicates"
    COLLECT_UNIQUE_NAMES = "collect_unique_names"
    SORT_NAMES = "sort_names"
    COMPARE_STRUCTS = "compare_structs"
    SELECT_MAXIMUM = "select_maximum"
    PROJECT_RESULT = "project_result"


@dataclass(frozen=True)
class ExplanationSettings:
    """Language and teaching style are independently configurable."""

    language: ExplanationLanguage | str = ExplanationLanguage.ENGLISH
    style: ExplanationStyle | str | None = None

    def __post_init__(self) -> None:
        try:
            language = ExplanationLanguage(self.language)
        except ValueError as error:
            raise ValueError(f"Unsupported explanation language: {self.language}") from error
        try:
            style = ExplanationStyle.NATIVE if self.style is None else ExplanationStyle(self.style)
        except ValueError as error:
            raise ValueError(f"Unsupported explanation style: {self.style}") from error
        object.__setattr__(self, "language", language)
        object.__setattr__(self, "style", style)


_EXPLANATIONS = {
    ExplanationTopic.GROUP_ROWS: {
        ("en-US", "native"): "Groups rows that share the same player ID.",
        ("en-US", "conversational"): "Rows with the same player ID go into the same group.",
        ("en-US", "technical"): "groupBy(\"player_id\") partitions rows by player ID.",
        ("te-IN", "native"): "ఒకే player ID ఉన్న వరుసలను ఒకే సమూహంగా విభజిస్తుంది.",
        ("te-IN", "conversational"): "ఒకే player ID ఉన్న rows అన్నీ ఒకే group లోకి వెళ్తాయి.",
        ("te-IN", "technical"): "groupBy(\"player_id\") ద్వారా rows ను player ID ప్రకారం partition చేస్తాం.",
        ("hi-IN", "native"): "एक ही player ID वाली पंक्तियों को एक समूह में रखा जाता है।",
        ("hi-IN", "conversational"): "Same player ID वाली rows एक ही group में जाती हैं।",
        ("hi-IN", "technical"): "groupBy(\"player_id\") rows को player ID के अनुसार partition करता है।",
    },
    ExplanationTopic.REMOVE_DUPLICATES: {
        ("en-US", "native"): "A repeated player name is excluded from the unique-name set.",
        ("en-US", "conversational"): "This name is already in the set, so we skip the duplicate.",
        ("en-US", "technical"): "collect_set() drops this duplicate player_name value.",
        ("te-IN", "native"): "ఈ ఆటగాడి పేరు ఇప్పటికే ఉంది కాబట్టి, పునరావృత పేరును ప్రత్యేక పేర్ల జాబితాలో చేర్చదు.",
        ("te-IN", "conversational"): "ఈ name ఇప్పటికే set లో ఉంది, కాబట్టి duplicate ని skip చేస్తాం.",
        ("te-IN", "technical"): "collect_set() ఈ duplicate player_name value ను తీసివేస్తుంది.",
        ("hi-IN", "native"): "यह खिलाड़ी का नाम पहले से मौजूद है, इसलिए इसे unique नामों में दोबारा शामिल नहीं किया जाता।",
        ("hi-IN", "conversational"): "Ye name set mein already hai, isliye duplicate ko skip karte hain.",
        ("hi-IN", "technical"): "collect_set() इस duplicate player_name value को हटा देता है।",
    },
    ExplanationTopic.COLLECT_UNIQUE_NAMES: {
        ("en-US", "native"): "Collects unique player names and sorts them alphabetically.",
        ("en-US", "conversational"): "We collect each player's unique names, then sort them alphabetically.",
        ("en-US", "technical"): "collect_set() gets unique player names; array_sort() orders them alphabetically.",
        ("te-IN", "native"): "ప్రతి ప్లేయర్‌కు సంబంధించిన ప్రత్యేకమైన పేర్లను సేకరించి, వాటిని అక్షర క్రమంలో అమర్చుతుంది.",
        ("te-IN", "conversational"): "ప్రతి player కి సంబంధించిన unique names ని collect చేసి, వాటిని alphabetical order లో sort చేస్తుంది.",
        ("te-IN", "technical"): "collect_set() ద్వారా unique player names తీసుకుని, array_sort() తో alphabetical ordering apply చేస్తాం.",
        ("hi-IN", "native"): "हर खिलाड़ी के अलग-अलग नाम इकट्ठा करके उन्हें वर्णमाला के क्रम में रखा जाता है।",
        ("hi-IN", "conversational"): "Har player ke unique names collect karke, unko alphabetical order mein sort karte hain.",
        ("hi-IN", "technical"): "collect_set() से unique player names लेते हैं और array_sort() से alphabetical order में sort करते हैं।",
    },
    ExplanationTopic.SORT_NAMES: {
        ("en-US", "native"): "Places the collected names in alphabetical order.",
        ("en-US", "conversational"): "Now the collected names are sorted alphabetically.",
        ("en-US", "technical"): "array_sort() orders the collected player names alphabetically.",
        ("te-IN", "native"): "సేకరించిన పేర్లను అక్షర క్రమంలో అమర్చుతుంది.",
        ("te-IN", "conversational"): "ఇప్పుడు collect చేసిన names ని alphabetical order లో sort చేస్తాం.",
        ("te-IN", "technical"): "array_sort() సేకరించిన player names కు alphabetical ordering ఇస్తుంది.",
        ("hi-IN", "native"): "इकट्ठा किए गए नामों को वर्णमाला के क्रम में रखा जाता है।",
        ("hi-IN", "conversational"): "Ab collected names ko alphabetical order mein sort karte hain.",
        ("hi-IN", "technical"): "array_sort() collected player names को alphabetical order में रखता है।",
    },
    ExplanationTopic.COMPARE_STRUCTS: {
        ("en-US", "native"): "Compares the candidate and current maximum field by field, from left to right.",
        ("en-US", "conversational"): "Compare the fields from left to right; the first difference decides which struct is greater.",
        ("en-US", "technical"): "Spark compares struct fields lexicographically; the first unequal field determines the ordering.",
        ("te-IN", "native"): "కొత్త విలువను ప్రస్తుత గరిష్ఠ విలువతో, ఎడమ నుంచి కుడికి ప్రతి field ఆధారంగా పోలుస్తుంది.",
        ("te-IN", "conversational"): "Fields ని left నుంచి right వరకు compare చేస్తాం; మొదట తేడా వచ్చిన field ఏ struct పెద్దదో చెబుతుంది.",
        ("te-IN", "technical"): "Spark struct fields ను lexicographically compare చేస్తుంది; మొదటి unequal field ordering ను నిర్ణయిస్తుంది.",
        ("hi-IN", "native"): "नए मान की तुलना मौजूदा अधिकतम मान से, बाएँ से दाएँ हर field के आधार पर की जाती है।",
        ("hi-IN", "conversational"): "Fields ko left se right compare karte hain; pehla difference batata hai kaunsa struct bada hai.",
        ("hi-IN", "technical"): "Spark struct fields को lexicographically compare करता है; पहला unequal field ordering तय करता है।",
    },
    ExplanationTopic.SELECT_MAXIMUM: {
        ("en-US", "native"): "Keeps the lexicographically greatest struct as the group's maximum.",
        ("en-US", "conversational"): "This struct wins the comparison and becomes the group's maximum.",
        ("en-US", "technical"): "max(struct(...)) selects the greatest struct using Spark's lexicographic ordering.",
        ("te-IN", "native"): "పోలికలో అత్యధికమైన struct ను ఆ సమూహపు గరిష్ఠ విలువగా ఉంచుతుంది.",
        ("te-IN", "conversational"): "ఈ struct comparison లో గెలిచింది, కాబట్టి group maximum గా ఉంటుంది.",
        ("te-IN", "technical"): "max(struct(...)) Spark lexicographic ordering ప్రకారం greatest struct ను ఎంచుకుంటుంది.",
        ("hi-IN", "native"): "तुलना में सबसे बड़ा struct उस समूह के अधिकतम मान के रूप में रखा जाता है।",
        ("hi-IN", "conversational"): "Ye struct comparison jeet gaya, ab ye group ka maximum hai.",
        ("hi-IN", "technical"): "max(struct(...)) Spark की lexicographic ordering से greatest struct चुनता है।",
    },
    ExplanationTopic.PROJECT_RESULT: {
        ("en-US", "native"): "Selects the requested columns and aliases for the final DataFrame.",
        ("en-US", "conversational"): "We keep the requested columns and give the output fields their selected names.",
        ("en-US", "technical"): "select() projects the requested columns and aliases into the result DataFrame.",
        ("te-IN", "native"): "చివరి DataFrame కోసం కోరిన నిలువు వరుసలను, వాటి కొత్త పేర్లతో ఎంపిక చేస్తుంది.",
        ("te-IN", "conversational"): "కావాల్సిన columns ని తీసుకుని, output లో మనం ఇచ్చిన aliases తో చూపిస్తాం.",
        ("te-IN", "technical"): "select() కోరిన columns మరియు aliases ను result DataFrame లో project చేస్తుంది.",
        ("hi-IN", "native"): "अंतिम DataFrame के लिए चुने गए columns और उनके aliases रखे जाते हैं।",
        ("hi-IN", "conversational"): "Required columns rakhte hain aur output fields ko diye gaye aliases se dikhate hain.",
        ("hi-IN", "technical"): "select() requested columns और aliases को result DataFrame में project करता है।",
    },
}


def generate_explanation(
    topic: ExplanationTopic | str,
    *,
    language: ExplanationLanguage | str = ExplanationLanguage.ENGLISH,
    style: ExplanationStyle | str | None = None,
) -> str:
    """Return a curated explanation for a visual event, independent of TTS."""
    try:
        topic = ExplanationTopic(topic)
    except ValueError as error:
        raise ValueError(f"Unsupported explanation topic: {topic}") from error
    settings = ExplanationSettings(language, style)
    return _EXPLANATIONS[topic][(settings.language.value, settings.style.value)]


def narration_segment_for_explanation(
    topic: ExplanationTopic | str,
    *,
    expected_duration_seconds: float,
    captions: Sequence[CaptionCue] = (),
    language: ExplanationLanguage | str = ExplanationLanguage.ENGLISH,
    style: ExplanationStyle | str | None = None,
) -> NarrationSegment:
    """Create an existing narration segment from a localized explanation."""
    settings = ExplanationSettings(language, style)
    return NarrationSegment(
        text=generate_explanation(topic, language=settings.language, style=settings.style),
        expected_duration_seconds=expected_duration_seconds,
        captions=tuple(captions),
        language=settings.language.value,
        explanation_style=settings.style.value,
    )
