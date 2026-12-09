"""Deterministic multilingual explanations for existing animation events."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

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

_OPERATION_EXPLANATIONS = {
    "en-US": {
        "input": "We begin with the input DataFrame. Each transformation produces the intermediate DataFrame used by the next step.",
        "filter": "filter() keeps rows whose condition is true and drops rows where it is false or null.",
        "select": "select() projects the requested columns and expressions into a new DataFrame.",
        "withColumn": "withColumn() evaluates an expression for each row, adding or replacing a column.",
        "groupBy": "groupBy() places rows with matching keys into groups so later aggregations can summarize them.",
        "agg": "agg() calculates summaries for each group and produces the intermediate result.",
        "aggregate_functions": "The requested summaries use {names}.",
        "join": "join() matches rows from two DataFrames using shared keys; the join type controls unmatched rows.",
        "orderBy": "orderBy() sorts the rows into a predictable sequence for the next step or for reading.",
        "window": "A window function calculates over related rows while keeping each input row. partitionBy() defines groups, and orderBy() defines their sequence.",
        "array_sort": "array_sort() orders the elements in each array, making the result predictable.",
        "action": "This DataFrame action inspects or counts the current result without changing the DataFrame.",
        "fallback": "This transformation changes the intermediate DataFrame used by the next step.",
        "final": "This is the final DataFrame produced by the lesson.",
        "collect_set": "collect_set() keeps one of each non-null value.",
        "collect_list": "collect_list() retains repeated non-null values.",
        "struct": "F.struct() bundles fields, and max() compares structs from left to right to select the greatest.",
        "sorted_aggregate": "array_sort() orders the resulting array.",
    },
    "te-IN": {
        "input": "మొదట input DataFrame తో ప్రారంభిస్తాం. ప్రతి transformation, తర్వాతి step ఉపయోగించే intermediate DataFrame ను తయారు చేస్తుంది.",
        "filter": "filter() condition true అయిన rows ను ఉంచి, false లేదా null అయిన rows ను తొలగిస్తుంది.",
        "select": "select() కోరిన columns మరియు expressions ను కొత్త DataFrame లోకి project చేస్తుంది.",
        "withColumn": "withColumn() ప్రతి row పై expression ను లెక్కించి, column ను జోడిస్తుంది లేదా భర్తీ చేస్తుంది.",
        "groupBy": "groupBy() ఒకే keys ఉన్న rows ను groups లో ఉంచుతుంది, తద్వారా తర్వాత aggregations వాటిని summarize చేయగలవు.",
        "agg": "agg() ప్రతి group కోసం summaries లెక్కించి intermediate result ను తయారు చేస్తుంది.",
        "aggregate_functions": "ఈ summaries కోసం {names} ఉపయోగిస్తాం.",
        "join": "join() రెండు DataFrames లోని rows ను shared keys తో match చేస్తుంది; join type unmatched rows ఏమవుతాయో నిర్ణయిస్తుంది.",
        "orderBy": "orderBy() rows ను తర్వాతి step లేదా చదవడానికి ఒక నిర్దిష్ట క్రమంలో అమర్చుతుంది.",
        "window": "Window function సంబంధిత rows పై లెక్కిస్తుంది, కానీ ప్రతి input row ను ఉంచుతుంది. partitionBy() groups ను, orderBy() వాటి క్రమాన్ని నిర్ణయిస్తాయి.",
        "array_sort": "array_sort() ప్రతి array లోని elements ను క్రమబద్ధం చేసి, ఫలితాన్ని predictable గా చేస్తుంది.",
        "action": "ఈ DataFrame action ప్రస్తుత ఫలితాన్ని inspect లేదా count చేస్తుంది; DataFrame ను మార్చదు.",
        "fallback": "ఈ transformation తర్వాతి step ఉపయోగించే intermediate DataFrame ను మారుస్తుంది.",
        "final": "ఇదే ఈ lesson ద్వారా వచ్చిన final DataFrame.",
        "collect_set": "collect_set() null కాని values లో ఒక్కొక్క ప్రత్యేకమైనదాన్ని మాత్రమే ఉంచుతుంది.",
        "collect_list": "collect_list() పునరావృతమైన null కాని values ను కూడా ఉంచుతుంది.",
        "struct": "F.struct() fields ను ఒకటిగా కూర్చుతుంది; max() structs ను ఎడమ నుంచి కుడికి పోల్చి పెద్దదాన్ని ఎంచుకుంటుంది.",
        "sorted_aggregate": "array_sort() వచ్చిన array ను క్రమబద్ధం చేస్తుంది.",
    },
    "hi-IN": {
        "input": "हम input DataFrame से शुरू करते हैं। हर transformation अगला step इस्तेमाल करने वाला intermediate DataFrame बनाता है।",
        "filter": "filter() true condition वाली rows रखता है और false या null वाली rows हटा देता है।",
        "select": "select() चुने गए columns और expressions को नए DataFrame में project करता है।",
        "withColumn": "withColumn() हर row पर expression की गणना करके column जोड़ता या बदलता है।",
        "groupBy": "groupBy() एक जैसी keys वाली rows को groups में रखता है, ताकि आगे aggregations उनका summary बना सकें।",
        "agg": "agg() हर group के summaries की गणना करके intermediate result बनाता है।",
        "aggregate_functions": "इन summaries के लिए {names} का उपयोग होता है।",
        "join": "join() दो DataFrames की rows को shared keys से match करता है; join type तय करता है कि unmatched rows का क्या होगा।",
        "orderBy": "orderBy() rows को अगले step या पढ़ने के लिए निश्चित क्रम में रखता है।",
        "window": "Window function संबंधित rows पर गणना करता है और हर input row को बनाए रखता है। partitionBy() groups और orderBy() उनका क्रम तय करते हैं।",
        "array_sort": "array_sort() हर array के elements को क्रम में रखता है, जिससे परिणाम predictable होता है।",
        "action": "यह DataFrame action मौजूदा result को inspect या count करता है, DataFrame को नहीं बदलता।",
        "fallback": "यह transformation अगले step के intermediate DataFrame को बदलता है।",
        "final": "यह इस lesson से बना final DataFrame है।",
        "collect_set": "collect_set() हर non-null value की एक ही प्रति रखता है।",
        "collect_list": "collect_list() दोहराई गई non-null values को भी रखता है।",
        "struct": "F.struct() fields को जोड़ता है और max() structs को बाएँ से दाएँ compare करके सबसे बड़ा चुनता है।",
        "sorted_aggregate": "array_sort() बने हुए array को क्रम में रखता है।",
    },
}

_STYLE_PREFIXES = {
    "en-US": {"native": "", "conversational": "Here, ", "technical": "In Spark, "},
    "te-IN": {"native": "", "conversational": "ఇక్కడ, ", "technical": "Spark లో, "},
    "hi-IN": {"native": "", "conversational": "यहाँ, ", "technical": "Spark में, "},
}

_MILESTONE_EXPLANATIONS = {
    "en-US": {
        "input": "We start with the input DataFrame; each step below builds the intermediate result for the next one.",
        "transition": "Next, let's see how this step changes the data.",
        "filter_check": "Let's apply the filter condition. Spark keeps rows where it evaluates to true and drops false or null results.",
        "filter_keep": "This row passes the condition, so it remains in the output.",
        "filter_keep_progress_1": "Spark continues checking the remaining rows with the same rule.",
        "filter_keep_progress_2": "Rows that pass continue into the result; rows that do not are left out.",
        "filter_drop": "This row does not pass the condition, so filter() leaves it out.",
        "filter_drop_progress_1": "The same test is applied here, and this row does not qualify for the result.",
        "filter_drop_progress_2": "Rows that fail the condition are excluded while matching rows continue through.",
        "result": "Now the step's output is ready for the next transformation.",
        "group_purpose": "We use groupBy() to place related rows together so Spark can calculate summaries for each group instead of treating every row separately.",
        "group_rows": "Rows with the same grouping key join the same group; the rows are still intact at this stage.",
        "group_progress_1": "Spark keeps placing rows with matching keys together; grouping does not calculate summaries yet.",
        "group_progress_2": "The same key rule is applied to the remaining rows, building the groups for the next step.",
        "group_result": "The groups are ready. The following agg() step can now summarize each one.",
        "agg_purpose": "Now agg() calculates the requested summaries from the grouped rows.",
        "agg_collect": "The collection grows from the group's input values. collect_set() keeps unique values, while collect_list() preserves repeats.",
        "agg_collect_progress_1": "The aggregate continues through the group and gathers the values needed for its summary.",
        "agg_collect_progress_2": "More input values contribute to the collection; the selected aggregate controls how repeats behave.",
        "agg_duplicate": "This repeated value is not added again by collect_set(); collect_list() would keep the repeat.",
        "agg_duplicate_progress_1": "collect_set() continues to ignore repeats, while collect_list() retains them.",
        "agg_duplicate_progress_2": "The set stays unique; a list would preserve each occurrence.",
        "agg_array": "The collected values are now represented in the aggregate output.",
        "agg_array_progress_1": "The collected result for another group is now available to the following transformation.",
        "agg_array_progress_2": "Each group's collected values are produced independently before the next step.",
        "agg_compare": "F.struct() bundles fields so max() can compare candidates from left to right; the first difference decides the winner.",
        "agg_compare_progress_1": "The same left-to-right comparison rule is applied to the next candidate struct.",
        "agg_compare_progress_2": "Spark checks the next candidate against the current maximum; the first differing field decides.",
        "agg_maximum": "The greatest struct is selected for the group and appears in the output row.",
        "agg_maximum_progress_1": "The maximum for another group is selected using the same comparison rule.",
        "agg_maximum_progress_2": "Each group keeps its own greatest struct in the aggregate result.",
        "agg_values": "The aggregate functions have calculated their summaries, producing the intermediate result rows.",
        "agg_values_progress_1": "The same requested summary is calculated for the next group.",
        "agg_values_progress_2": "Each remaining group receives its own aggregate result.",
        "join_purpose": "join() brings related records together by comparing the chosen key in both DataFrames.",
        "join_match": "These keys match, so the corresponding records can be combined in the joined output.",
        "join_match_progress_1": "The join keeps combining records wherever the keys match.",
        "join_match_progress_2": "This is the same key-based rule applied to another matching pair.",
        "join_unmatched": "There is no matching key on the other side. The join type determines whether this record is kept.",
        "join_unmatched_progress_1": "This record has no partner; the selected join type decides whether it stays.",
        "join_unmatched_progress_2": "Spark checks unmatched records the same way, according to the join type.",
        "join_result": "The matching records have been combined into the join result.",
        "window_partition": "partitionBy() separates rows into independent groups for the window calculation, while keeping each row in place.",
        "window_order": "Within each partition, orderBy() establishes the sequence used by the window function.",
        "window_value": "The window function calculates a value for this row using its partition and ordering, without collapsing the rows.",
        "window_value_progress_1": "The window calculation continues for another row in the ordered partition.",
        "window_value_progress_2": "Each row gets its own value from the surrounding partition and sort order.",
        "window_result": "The calculated window values are now part of the resulting DataFrame.",
        "order_purpose": "orderBy() sorts the rows to make their order predictable for later processing or reading.",
        "order_rows": "Rows are placed according to the requested sort keys and directions.",
        "order_progress_1": "The remaining rows continue into their positions under the same sort rule.",
        "order_progress_2": "Spark applies the requested ordering consistently across the rest of the DataFrame.",
        "order_result": "The rows are now in their requested order.",
        "select_project": "select() keeps the requested columns or expressions and forms a new DataFrame from them.",
        "select_sort": "array_sort() orders the array elements, so the resulting sequence is predictable.",
        "select_sort_progress_1": "The array is being built in order; each next position follows the same sorting rule.",
        "select_sort_progress_2": "Spark continues placing elements according to their sorted order.",
        "select_result": "The selected columns and calculated expressions form the output DataFrame.",
        "with_column_start": "withColumn() evaluates an expression for each row to add a derived column or replace an existing one.",
        "with_column_change": "The expression has been evaluated for this row; the output shows the updated record.",
        "with_column_progress_1": "The same expression is evaluated independently for each remaining row.",
        "with_column_progress_2": "Each record keeps its existing fields while the derived value is added or replaced.",
        "with_column_result": "The updated records now form the resulting DataFrame.",
        "action": "This action inspects or counts the current result; it does not transform the DataFrame.",
        "fallback": "This step produces an intermediate DataFrame for the next operation.",
        "aggregate_functions": "The summaries use {names}.",
    },
    "te-IN": {
        "input": "మొదట input DataFrame తో ప్రారంభిస్తాం; ప్రతి step తర్వాతి దశకు intermediate result ను తయారు చేస్తుంది.",
        "transition": "తర్వాత, ఈ step data ను ఎలా మారుస్తుందో చూద్దాం.",
        "filter_check": "ఇప్పుడు filter condition ను వర్తింపజేద్దాం. true అయితే Spark row ను ఉంచి, false లేదా null అయితే తొలగిస్తుంది.",
        "filter_keep": "ఈ row condition ను తీరుస్తుంది, కాబట్టి output లో ఉంటుంది.",
        "filter_keep_progress_1": "మిగిలిన rows పై కూడా Spark ఇదే condition ను పరీక్షిస్తుంది.",
        "filter_keep_progress_2": "Condition తీరిన rows result లోకి వెళ్తాయి; మిగతావి బయటకు వెళ్తాయి.",
        "filter_drop": "ఈ row condition ను తీరచేయదు, కాబట్టి filter() దీన్ని output లో ఉంచదు.",
        "filter_drop_progress_1": "ఇక్కడ కూడా అదే పరీక్ష జరుగుతుంది; ఈ row result కు సరిపోదు.",
        "filter_drop_progress_2": "Condition తీరని rows తొలగిపోతాయి, సరిపోయినవి కొనసాగుతాయి.",
        "result": "ఇప్పుడు ఈ step యొక్క output తర్వాతి transformation కు సిద్ధంగా ఉంది.",
        "group_purpose": "ప్రతి row ను విడిగా చూడకుండా, సంబంధిత rows ను groups లో ఉంచేందుకు groupBy() ఉపయోగిస్తాం; అప్పుడు ప్రతి group కు summary లెక్కించవచ్చు.",
        "group_rows": "ఒకే grouping key ఉన్న rows ఒకే group లో చేరతాయి; ఈ దశలో rows ఇంకా మారవు.",
        "group_progress_1": "మిగిలిన rows లోనూ ఒకే keys ఉన్నవి కలుస్తాయి; ఇంకా summaries లెక్కించబడవు.",
        "group_progress_2": "తర్వాతి step కోసం groups తయారవుతుండగా అదే key నియమం వర్తిస్తుంది.",
        "group_result": "Groups సిద్ధంగా ఉన్నాయి. ఇప్పుడు agg() ప్రతి group కు summary లెక్కించగలదు.",
        "agg_purpose": "ఇప్పుడు agg() grouped rows నుంచి కోరిన summaries ను లెక్కిస్తుంది.",
        "agg_collect": "Group లోని input values నుంచి collection తయారవుతుంది. collect_set() ప్రత్యేక values ను ఉంచుతుంది; collect_list() repeats ను కూడా ఉంచుతుంది.",
        "agg_collect_progress_1": "Summary కోసం కావాల్సిన values ను aggregate group నుంచి సేకరిస్తూనే ఉంటుంది.",
        "agg_collect_progress_2": "మరిన్ని input values collection లో చేరతాయి; repeats ఎలా ఉంటాయో aggregate నిర్ణయిస్తుంది.",
        "agg_duplicate": "ఈ repeated value ను collect_set() మళ్లీ చేర్చదు; collect_list() అయితే repeat ను ఉంచుతుంది.",
        "agg_duplicate_progress_1": "collect_set() repeats ను మళ్లీ చేర్చదు; collect_list() వాటిని ఉంచుతుంది.",
        "agg_duplicate_progress_2": "Set ప్రత్యేక values నే ఉంచుతుంది; list ప్రతి occurrence ను నిలుపుతుంది.",
        "agg_array": "సేకరించిన values ఇప్పుడు aggregate output లో కనిపిస్తున్నాయి.",
        "agg_array_progress_1": "మరో group యొక్క collected result తర్వాతి transformation కు సిద్ధమైంది.",
        "agg_array_progress_2": "ప్రతి group values విడిగా తయారవుతాయి; తర్వాతి step వాటిని ఉపయోగిస్తుంది.",
        "agg_compare": "F.struct() fields ను కూర్చుతుంది; max() అభ్యర్థులను ఎడమ నుంచి కుడికి పోల్చి, మొదటి తేడాతో పెద్దదాన్ని నిర్ణయిస్తుంది.",
        "agg_compare_progress_1": "తర్వాతి candidate struct ను కూడా ఇదే ఎడమ నుంచి కుడి నియమంతో పోలుస్తాం.",
        "agg_compare_progress_2": "ప్రస్తుత maximum తో candidate ను పోల్చి, మొదటి తేడా వచ్చిన field ను చూస్తాం.",
        "agg_maximum": "అత్యధికమైన struct group కోసం ఎంచుకుని output row లో కనిపిస్తుంది.",
        "agg_maximum_progress_1": "ఇంకో group కు maximum struct ను ఇదే పోలిక నియమంతో ఎంచుకుంటాం.",
        "agg_maximum_progress_2": "ప్రతి group తన greatest struct ను aggregate result లో ఉంచుతుంది.",
        "agg_values": "Aggregate functions summaries ను లెక్కించాయి; వాటితో intermediate result rows తయారయ్యాయి.",
        "agg_values_progress_1": "తర్వాతి group కోసం కూడా కోరిన summary లెక్కించబడుతుంది.",
        "agg_values_progress_2": "మిగిలిన ప్రతి group కు దాని స్వంత aggregate result వస్తుంది.",
        "join_purpose": "join() రెండు DataFrames లోని ఎంచుకున్న key ను పోల్చి సంబంధిత records ను కలుపుతుంది.",
        "join_match": "ఈ keys సరిపోతున్నాయి, కాబట్టి ఈ records ను joined output లో కలపవచ్చు.",
        "join_match_progress_1": "Keys సరిపోయిన ప్రతిచోటా join records ను కలుపుతూనే ఉంటుంది.",
        "join_match_progress_2": "మరో matching pair పై కూడా ఇదే key ఆధారిత నియమం వర్తిస్తుంది.",
        "join_unmatched": "ఇతర వైపు సరిపోయే key లేదు. ఈ record ఉండాలా వద్దా అనేది join type నిర్ణయిస్తుంది.",
        "join_unmatched_progress_1": "ఈ record కు జత లేదు; ఎంచుకున్న join type ఇది ఉండాలో లేదో నిర్ణయిస్తుంది.",
        "join_unmatched_progress_2": "Unmatched records పై కూడా join type ప్రకారం ఇదే నియమం వర్తిస్తుంది.",
        "join_result": "సరిపోయిన records ఇప్పుడు join result లో కలిశాయి.",
        "window_partition": "partitionBy() window లెక్కింపు కోసం rows ను వేరు వేరు groups గా చేస్తుంది; ప్రతి row అలాగే ఉంటుంది.",
        "window_order": "ప్రతి partition లో orderBy() window function ఉపయోగించే క్రమాన్ని నిర్ణయిస్తుంది.",
        "window_value": "ఈ row కు partition మరియు ordering ఆధారంగా window function విలువను లెక్కిస్తుంది; rows ను కలిపి ఒకటిగా చేయదు.",
        "window_value_progress_1": "క్రమబద్ధమైన partition లో తర్వాతి row కు window calculation కొనసాగుతుంది.",
        "window_value_progress_2": "Partition మరియు sort order ఆధారంగా ప్రతి row కు ప్రత్యేక value వస్తుంది.",
        "window_result": "లెక్కించిన window values ఇప్పుడు resulting DataFrame లో ఉన్నాయి.",
        "order_purpose": "orderBy() తర్వాతి processing లేదా చదవడానికి rows ను నిర్దిష్ట క్రమంలో అమర్చుతుంది.",
        "order_rows": "కోరిన sort keys మరియు directions ప్రకారం rows అమర్చబడుతున్నాయి.",
        "order_progress_1": "మిగిలిన rows కూడా అదే sort నియమం ప్రకారం తమ స్థానాలకు వెళ్తాయి.",
        "order_progress_2": "మిగతా DataFrame అంతటా Spark ఇదే ordering ను వర్తింపజేస్తుంది.",
        "order_result": "Rows ఇప్పుడు కోరిన క్రమంలో ఉన్నాయి.",
        "select_project": "select() కోరిన columns లేదా expressions ను ఉంచి, వాటితో కొత్త DataFrame ను తయారు చేస్తుంది.",
        "select_sort": "array_sort() array elements ను క్రమబద్ధం చేసి, ఫలిత క్రమాన్ని predictable గా చేస్తుంది.",
        "select_sort_progress_1": "Array క్రమంలో తయారవుతోంది; తర్వాతి స్థానానికి కూడా ఇదే sorting నియమం వర్తిస్తుంది.",
        "select_sort_progress_2": "క్రమబద్ధమైన output లో elements ను Spark కొనసాగిస్తూ ఉంచుతుంది.",
        "select_result": "ఎంచుకున్న columns మరియు లెక్కించిన expressions output DataFrame ను తయారు చేస్తాయి.",
        "with_column_start": "withColumn() ప్రతి row పై expression ను లెక్కించి derived column ను జోడిస్తుంది లేదా ఉన్నదాన్ని భర్తీ చేస్తుంది.",
        "with_column_change": "ఈ row పై expression లెక్కించబడింది; output లో మారిన record కనిపిస్తుంది.",
        "with_column_progress_1": "మిగిలిన ప్రతి row పై కూడా ఇదే expression విడిగా లెక్కించబడుతుంది.",
        "with_column_progress_2": "Derived value జోడించేటప్పుడు లేదా మార్చేటప్పుడు record లోని ఇతర fields అలాగే ఉంటాయి.",
        "with_column_result": "మార్చిన records ఇప్పుడు resulting DataFrame గా ఏర్పడ్డాయి.",
        "action": "ఈ action ప్రస్తుత result ను inspect లేదా count చేస్తుంది; DataFrame ను మార్చదు.",
        "fallback": "ఈ step తర్వాతి operation కోసం intermediate DataFrame ను తయారు చేస్తుంది.",
        "aggregate_functions": "ఈ summaries కోసం {names} ఉపయోగిస్తాం.",
    },
    "hi-IN": {
        "input": "हम input DataFrame से शुरू करते हैं; हर step अगले चरण के लिए intermediate result बनाता है।",
        "transition": "अब देखते हैं कि यह step data को कैसे बदलता है।",
        "filter_check": "अब filter condition लगाते हैं। Spark true होने पर row रखता है और false या null होने पर हटा देता है।",
        "filter_keep": "यह row condition को पूरा करती है, इसलिए output में रहती है।",
        "filter_keep_progress_1": "Spark बाकी rows पर भी यही condition जाँचता है।",
        "filter_keep_progress_2": "Condition पूरी करने वाली rows result में जाती हैं; बाकी बाहर रहती हैं।",
        "filter_drop": "यह row condition को पूरा नहीं करती, इसलिए filter() इसे output से हटा देता है।",
        "filter_drop_progress_1": "यहाँ भी वही जाँच होती है; यह row result के योग्य नहीं है।",
        "filter_drop_progress_2": "Condition पूरी न करने वाली rows हटती हैं और matching rows आगे जाती हैं।",
        "result": "अब इस step का output अगले transformation के लिए तैयार है।",
        "group_purpose": "हर row को अलग देखने के बजाय, संबंधित rows को groups में रखने के लिए groupBy() इस्तेमाल करते हैं, ताकि हर group का summary निकले।",
        "group_rows": "एक जैसी grouping key वाली rows एक group में जुड़ती हैं; इस चरण में rows अभी बदली नहीं हैं।",
        "group_progress_1": "बाकी rows में भी समान keys साथ आती हैं; अभी summaries की गणना नहीं होती।",
        "group_progress_2": "अगले step के लिए groups बनते समय यही key नियम लागू रहता है।",
        "group_result": "Groups तैयार हैं। अब agg() हर group का summary निकाल सकता है।",
        "agg_purpose": "अब agg() grouped rows से मांगे गए summaries की गणना करता है।",
        "agg_collect": "Group की input values से collection बनता है। collect_set() unique values रखता है, जबकि collect_list() repeats भी रखता है।",
        "agg_collect_progress_1": "Group से summary के लिए जरूरी values इकट्ठी होती रहती हैं।",
        "agg_collect_progress_2": "और input values collection में आती हैं; repeats का व्यवहार aggregate तय करता है।",
        "agg_duplicate": "collect_set() इस repeated value को फिर से नहीं जोड़ता; collect_list() इसे रखता है।",
        "agg_duplicate_progress_1": "collect_set() repeats को नहीं जोड़ता, जबकि collect_list() उन्हें रखता है।",
        "agg_duplicate_progress_2": "Set unique values रखता है; list हर occurrence बचाती है।",
        "agg_array": "इकट्ठा की गई values अब aggregate output में दिखाई देती हैं।",
        "agg_array_progress_1": "एक और group का collected result अगले transformation के लिए तैयार है।",
        "agg_array_progress_2": "हर group की values अलग बनती हैं और अगला step उनका उपयोग करता है।",
        "agg_compare": "F.struct() fields को जोड़ता है; max() candidates को बाएँ से दाएँ compare करता है और पहला अंतर विजेता तय करता है।",
        "agg_compare_progress_1": "अगले candidate struct पर भी यही left-to-right तुलना लागू होती है।",
        "agg_compare_progress_2": "मौजूदा maximum से candidate compare करते हैं; पहला अलग field फैसला करता है।",
        "agg_maximum": "सबसे बड़ा struct group के लिए चुना गया है और output row में दिखता है।",
        "agg_maximum_progress_1": "दूसरे group का maximum struct भी इसी तुलना से चुना जाता है।",
        "agg_maximum_progress_2": "हर group अपना greatest struct aggregate result में रखता है।",
        "agg_values": "Aggregate functions ने summaries निकालकर intermediate result rows बना दी हैं।",
        "agg_values_progress_1": "अगले group के लिए भी मांगा गया summary निकाला जाता है।",
        "agg_values_progress_2": "बाकी हर group को अपना aggregate result मिलता है।",
        "join_purpose": "join() दोनों DataFrames की चुनी हुई key मिलाकर संबंधित records को जोड़ता है।",
        "join_match": "ये keys match करती हैं, इसलिए संबंधित records joined output में साथ आ सकते हैं।",
        "join_match_progress_1": "जहाँ keys match करती हैं, join records को साथ जोड़ता रहता है।",
        "join_match_progress_2": "एक और matching pair पर यही key वाला नियम लागू होता है।",
        "join_unmatched": "दूसरी तरफ matching key नहीं है। यह record रहेगा या नहीं, join type तय करता है।",
        "join_unmatched_progress_1": "इस record का partner नहीं है; चुना गया join type तय करता है कि यह रहेगा या नहीं।",
        "join_unmatched_progress_2": "Unmatched records पर भी join type के अनुसार यही नियम लागू होता है।",
        "join_result": "Matching records अब join result में जुड़ गए हैं।",
        "window_partition": "partitionBy() window calculation के लिए rows को अलग groups में रखता है, लेकिन हर row बनी रहती है।",
        "window_order": "हर partition के अंदर orderBy() window function के लिए क्रम तय करता है।",
        "window_value": "Window function partition और ordering के आधार पर इस row का value निकालता है, rows को समेटता नहीं है।",
        "window_value_progress_1": "Ordered partition में अगली row के लिए window calculation जारी रहती है।",
        "window_value_progress_2": "Partition और sort order से हर row को उसका अलग value मिलता है।",
        "window_result": "गणना किए गए window values अब resulting DataFrame में हैं।",
        "order_purpose": "orderBy() rows को आगे processing या पढ़ने के लिए एक निश्चित क्रम में रखता है।",
        "order_rows": "Rows मांगी गई sort keys और directions के अनुसार रखी जा रही हैं।",
        "order_progress_1": "बाकी rows भी उसी sorting नियम के अनुसार अपनी जगह पर जाती हैं।",
        "order_progress_2": "Spark पूरे बचे हुए DataFrame पर इसी ordering को लागू करता है।",
        "order_result": "Rows अब मांगे गए क्रम में हैं।",
        "select_project": "select() चुने गए columns या expressions रखकर नया DataFrame बनाता है।",
        "select_sort": "array_sort() array elements को क्रम में रखता है, इसलिए result का क्रम predictable होता है।",
        "select_sort_progress_1": "Array क्रम से बन रही है; अगली position भी यही sorting rule अपनाती है।",
        "select_sort_progress_2": "Spark sorted output में elements को क्रम से रखता रहता है।",
        "select_result": "चुने गए columns और calculated expressions output DataFrame बनाते हैं।",
        "with_column_start": "withColumn() हर row पर expression की गणना करके derived column जोड़ता या मौजूदा column बदलता है।",
        "with_column_change": "इस row के लिए expression की गणना हो गई है; output में updated record दिखता है।",
        "with_column_progress_1": "बाकी हर row पर भी यही expression अलग से calculate होता है।",
        "with_column_progress_2": "Derived value जोड़ने या बदलने पर record के बाकी fields बने रहते हैं।",
        "with_column_result": "Updated records अब resulting DataFrame बनाते हैं।",
        "action": "यह action मौजूदा result को inspect या count करता है; DataFrame को नहीं बदलता।",
        "fallback": "यह step अगले operation के लिए intermediate DataFrame बनाता है।",
        "aggregate_functions": "इन summaries के लिए {names} का उपयोग होता है।",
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


def generate_operation_explanation(
    operation: str,
    *,
    aggregate_functions: Sequence[str] = (),
    curated_text: str | None = None,
    windowed: bool = False,
    structured: bool = False,
    include_input: bool = False,
    include_final: bool = False,
    language: ExplanationLanguage | str = ExplanationLanguage.ENGLISH,
    style: ExplanationStyle | str | None = None,
) -> str:
    """Compose a localized, data-independent explanation for one scene."""
    settings = ExplanationSettings(language, style)
    messages = _OPERATION_EXPLANATIONS[settings.language.value]
    if windowed:
        operation_key = "window"
    elif operation in {"count", "collect", "first", "take", "show"}:
        operation_key = "action"
    else:
        operation_key = operation if operation in messages else "fallback"

    explanation = curated_text or messages[operation_key]
    if structured and operation_key != "agg":
        explanation = " ".join((explanation, messages["struct"]))
    if operation_key == "agg":
        details = []
        functions = set(aggregate_functions)
        if "collect_set" in functions:
            details.append(messages["collect_set"])
        if "collect_list" in functions:
            details.append(messages["collect_list"])
        if "max_struct" in functions or "struct" in functions:
            details.append(messages["struct"])
        if "array_sort" in functions:
            details.append(messages["sorted_aggregate"])
        names = ", ".join(
            "max(struct(...))" if name == "max_struct" else f"{name}()"
            for name in dict.fromkeys(aggregate_functions)
        )
        if names:
            details.insert(0, messages["aggregate_functions"].format(names=names))
        if details:
            explanation = " ".join((explanation, *details))

    parts = []
    if include_input:
        parts.append(messages["input"])
    prefix = _STYLE_PREFIXES[settings.language.value][settings.style.value]
    parts.append(prefix + explanation if prefix else explanation)
    if include_final:
        parts.append(messages["final"])
    return " ".join(parts)


def generate_milestone_explanation(
    milestones: Sequence[str],
    *,
    aggregate_functions: Sequence[str] = (),
    milestone_texts: Mapping[str, str] | None = None,
    include_input: bool = False,
    include_transition: bool = False,
    include_final: bool = False,
    language: ExplanationLanguage | str = ExplanationLanguage.ENGLISH,
    style: ExplanationStyle | str | None = None,
) -> str:
    """Return concise speech for distinct educational events in one frame."""
    settings = ExplanationSettings(language, style)
    messages = _MILESTONE_EXPLANATIONS[settings.language.value]
    event_texts = list(dict.fromkeys(
        (milestone_texts or {}).get(
            milestone,
            messages.get(milestone, messages["fallback"]),
        )
        for milestone in milestones
    ))
    if aggregate_functions and "agg_purpose" in milestones:
        names = ", ".join(
            "max(struct(...))" if name == "max_struct" else f"{name}()"
            for name in dict.fromkeys(aggregate_functions)
        )
        event_texts.append(messages["aggregate_functions"].format(names=names))

    parts = []
    if include_input:
        parts.append(messages["input"])
    if include_transition:
        parts.append(messages["transition"])
    prefix = (
        _STYLE_PREFIXES[settings.language.value][settings.style.value]
        if include_input
        else ""
    )
    if event_texts:
        event_texts[0] = prefix + event_texts[0] if prefix else event_texts[0]
        parts.extend(event_texts)
    if include_final:
        parts.append(_OPERATION_EXPLANATIONS[settings.language.value]["final"])
    return " ".join(parts)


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
