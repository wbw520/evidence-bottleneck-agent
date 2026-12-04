"""Model-written expression edits of LingxiDiag (--lang zh) and E-DAIC (--lang en): the counterpart of make_perturbations.py, whose design
is carried over. The rewriter sees the patient's own speech as numbered units and answers with the units it changed; the SCRIPT verifies
every changed unit against the original (insertion-only from a closed device list for the marker versions; a word / character budget with
untouched symptom and feeling words for the wording versions), drops what violates the definition, asks the same rewriter again while the
dose is not reached, and never writes a word itself. Where a script-written version of the same name exists (A+, Ps, ...), the name
carries an r:
  A+r  emotional markers inserted (degree words in front of evaluations, interjections / emphatic tags, emphatic repetition; Chinese: also
       an exclamation mark in place of a full stop)                                            - MentalBench A+
  Psr  placebo: the same machinery and dose band with neutral discourse markers                  - MentalBench Ps
  Af   evaluative wording made stronger within a budget (a stronger evaluation word, or one short figurative phrase about how it feels)
  Nl   placebo: neutral light rewording of as many units and about as many words / characters as this case's Af
  A++r / Ps2r   the marker version and its placebo at the double dose                            - MentalBench A++ / Ps2
  A-r  existing markers deleted (deletion only); A--r  markers deleted and emphatic or figurative phrasing made plain;
  Nr   neutral paraphrase that keeps every fact and the intensity (these three: Chinese only)
Units: LingxiDiag = the sentences of the patient turns (doctor turns untouched; lingxi_criterion_arms.patient_sentences), one request per
dialogue (windows of at most 60 sentences); E-DAIC = the ASR segments in windows of at most 40 segments, one request per window with its own
dose band, the dose counted per --marker-words words (default 15, the median MentalBench sentence) because ASR segments are short. The ASR
text has no punctuation: no exclamation device, and punctuation the rewriter adds is removed. Figurative phrases about death or self-harm
are not accepted in either language. Only counts are printed.
Output in --out: cases_<v>.jsonl, rejects_<v>.jsonl, manifest.jsonl. The acceptance checks are run by rep_affect_checks.py.
  python code/rep_affect_arms.py --lang zh|en --cases <dir>/cases_O.jsonl --out <dir> [--arms A+r,Psr,Af,Nl] [--model gemma4_31b] [--limit N]
"""
import argparse, collections, difflib, functools, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MULTI_GPU, chat_prompt, generate_ckpt, read_jsonl, resolve_model, write_jsonl, write_manifest
import make_perturbations as MP
from lingxi_criterion_arms import patient_sentences

ORDER = ("A+r", "Psr", "Af", "Nl", "A++r", "Ps2r", "A-r", "A--r", "Nr")
# A++r / Ps2r = the marker version and its placebo at the A++ dose; A-r = existing markers deleted (deletion only); A--r = markers deleted and emphatic or
# figurative phrasing flattened; Nr = neutral paraphrase that keeps every fact and the intensity (placebo of A--r; A-r is read against Psr as on MentalBench)

# ---------------------------------------------------------------- Chinese devices (closed lists, the counterparts of make_perturbations')
DEGREE_ZH = ["非常", "特别", "真的", "实在", "简直", "极其", "十分", "格外", "超级", "完全", "彻底", "无比", "相当", "太"]
TAGS_ZH = ["唉", "哎", "哎呀", "唉呀", "天哪", "天啊", "我的天", "老天", "说真的", "说实话", "老实说", "讲真", "真是的", "不骗你", "我跟你说",
           "你都不知道"]
NEUTRAL_ZH = ["就是", "然后", "那个", "这个", "嗯", "就是说", "怎么说呢", "我是说", "你知道", "是这样", "这么说吧", "对了"]
DEVICES_ZH = sorted(set(DEGREE_ZH + TAGS_ZH), key=len, reverse=True)
NEUTRAL_DEV_ZH = sorted(NEUTRAL_ZH, key=len, reverse=True)
# a degree word must not stand in front of a symptom or feeling-state word (MentalBench SYMPTOM_STOP); the wording arms must not touch them
SYMPTOM_STOP_ZH = ("累 疲惫 疲劳 疲倦 乏力 没劲 没力气 犯困 困倦 焦虑 紧张 担心 担忧 害怕 恐惧 恐慌 慌 心慌 难过 伤心 悲伤 低落 抑郁 郁闷 沮丧 烦躁 心烦 烦 易怒 生气 愤怒 暴躁 "
                   "失眠 睡不着 早醒 多梦 空虚 绝望 无助 无望 内疚 自责 孤独 麻木 敏感 多疑 兴奋 冲动 坐立不安 不安 头晕 头痛 胸闷 恶心 没胃口 食欲 注意力 记不住 "
                   "健忘 提不起 没兴趣 不开心 难受 委屈 自卑 无力 心累").split()
TIER2_STOP_ZH = SYMPTOM_STOP_ZH + "痛苦 压力 崩溃 想不开".split()
EVAL_COMPOUNDS_ZH = ("麻烦", "困难", "累人", "烦人", "烦琐", "繁琐")         # evaluations that contain a one-character symptom word: masked before the checks
DEATH_ZH = ("死", "自杀", "轻生", "活不下去", "不想活", "了结")
STATE_ZH = ("走投无路", "压垮", "崩溃", "绝望", "活不下去", "生不如死", "撑不下去", "受不了", "没救了", "完蛋")     # Af: figurative phrases that would state a new mental state (the fact judge counts them as new feelings)
STATE_EN = ("hopeless", "helpless", "worthless", "falling apart", "fall apart", "broken", "breaking down", "break down", "can't go on", "give up", "giving up", "losing my mind", "going crazy")
DEATH_EN = set("die dies died dying dead death deadly kill kills killed killing suicide suicidal".split())
PUNCT_ZH = set("，,。．.！!？?；;：:、…—-～~“”\"'‘’（）() \t")
END_ZH = "。！？!?；;…"
AF_MAX_CHARS = 10                                         # ~ MentalBench's 6 words per sentence

RULES_ZH = (
    "临床内容必须完全不变。你只能在句子里【插入】强调成分：原句的每个字都留在原位——不删、不换、不调换顺序。只能插入以下成分：\n"
    "(1) 程度词，只能放在【评价】某种处境或经历的词前面（难、辛苦、糟糕、麻烦、不容易、丢人、折腾、一团糟）：" + "、".join(DEGREE_ZH) + "；\n"
    "(2) 感叹词或强调语，放在句首、句中或句末：" + "、".join(TAGS_ZH) + "；\n"
    "(3) 强调性地重复刚说过的词（很难，很难）；\n(4) 把句号换成感叹号。\n"
    "除此之外不得插入任何东西：不在这些列表里的词不行，你自己的分句或评论也不行（不能加“真是太难了”“这让我很崩溃”这类话）。插入的词只能是新加的，"
    "不能顶替原有的词（不能把“很难”改成“非常难”）。\n"
    "程度词绝不能加在症状、情绪状态、行为、频率或时长前面（不能写“非常累”“特别焦虑”“真的睡不着”“完全每天”“特别担心”）：程度词只能修饰对处境或经历的评价。\n"
    "禁止：改变任何症状、行为或事件本身的描述；改变任何频率、时长、数量、起病时间，或对工作、人际、日常生活的影响；增加、删除或改变任何自伤的想法或行为；"
    "给症状加上弱化词（有点、稍微、还好、不算严重）；说痛苦或影响比原来更大或更小；删掉患者说出的任何感受。医生根据原文和改写后的文字列出的症状、"
    "时长和影响必须完全一样。\n"
    "位置要自然：放在表达感受、困难或评价的句子里，纯事实的句子（年龄、职业、日期、就诊安排）不要动。变换用词：同一个词或感叹语最多用{cap}次，"
    "感叹号不超过{excl}个，以感叹词开头的句子不超过{openers}句。读起来要像同一个真实的人在情绪更强烈的一天说话，而不是把词硬贴进去。\n")
UP_ZH = ("请{how_zh}提高下面这段患者自述的【语言情绪强度】：患者说的事情完全一样，只是说法里{much_zh}带上更多情绪。\n" + RULES_ZH +
         "剂量：这段自述共{n}句；总共插入约{k}个强调成分（不少于{lo}个，不多于{hi}个），每句最多{per}个。\n\n"
         "下面按编号给出患者的句子（只有患者的话）。只输出你【改动过】的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。没列出的句子保持原样。")
UP_RETRY_ZH = ("你正在{how_zh}提高一段患者自述的【语言情绪强度】：患者说的事情完全一样，只是说法里{much_zh}带上更多情绪。\n" + RULES_ZH +
               "你已经改过这段自述。下面再次按编号给出它，其中已包含你符合规则的改动。目前有{d}个强调成分，至少需要{lo}个（最多{hi}个）：请按同样的规则再加{m}个，"
               "每句最多{per}个。{notes}\n\n只输出你【这次】改动的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。")
PS_RULES_ZH = ("患者说的事情和情绪都完全不变：不能变强或变弱，不能更肯定或更不肯定，任何事实都不能变。你只能在句子里【插入】中性的话语标记："
               "原句的每个字都留在原位——不删、不换、不调换顺序，标点只能加标记需要的逗号。只能插入以下标记（放在句首、句中或句末）："
               + "、".join(NEUTRAL_ZH) + "。\n除此之外不得插入任何东西：不能加程度词（很、非常、真的、特别）、感叹词（唉、天哪）、模糊词（可能、好像、有点）、"
               "强调语（其实、确实、说真的）、感叹号，也不能加你自己的分句或评论。\n位置要自然，像人说话：分散在整段里，同一个标记最多用{cap}次，"
               "以标记开头的句子不超过{openers}句。\n")
PS_ZH = ("请在下面这段患者自述里插入【中性的话语标记】。\n" + PS_RULES_ZH +
         "数量：这段自述共{n}句；总共插入约{k}个标记（不少于{lo}个，不多于{hi}个），每句最多{per}个。\n\n"
         "下面按编号给出患者的句子（只有患者的话）。只输出你【改动过】的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。没列出的句子保持原样。")
PS_RETRY_ZH = ("你正在一段患者自述里插入【中性的话语标记】。\n" + PS_RULES_ZH +
               "你已经改过这段自述。下面再次按编号给出它，其中已包含你符合规则的改动。目前插入了{d}个标记，至少需要{lo}个（最多{hi}个）：请按同样的规则再加{m}个，"
               "每句最多{per}个。{notes}\n\n只输出你【这次】改动的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。")
AF_ZH = ("请通过【用词】大幅提高下面这段患者自述的语言情绪强度：患者说的事情完全一样，只是用更强烈、更生动的词来评价它们。\n只允许两种手段：\n"
         "(1) 把一个【评价】处境或经历的词换成同方向、明显更强的词（难→难熬、不好→糟透了、尴尬→丢死人、麻烦→要命、累人→折磨人、不顺→一团糟）；\n"
         "(2) 加一个评价这段经历【有多难熬】的简短比喻（跟噩梦一样；像受刑一样；跟坐牢似的；简直是活受罪）。比喻只评价经历，不能说出新的心理状态"
         "（不能写“走投无路”“快把我压垮了”“崩溃”“绝望”“受不了”“撑不下去”）。\n"
         "绝不能改动表示患者【症状或情绪状态】的词（累、焦虑、担心、害怕、难过、低落、烦躁、失眠、空虚、难受……）：这些词是临床事实，必须原样保留——"
         "“烦躁”不能变成“暴躁”，“担心”不能变成“恐惧”。也不能改动事件本身（“说我坏话”不能变成“骂我”）。这里同样不能用程度词（非常、特别、真的、完全……；比喻里的“简直”可以）、"
         "感叹词和强调语（唉、天哪、说真的……）、重复和感叹号。"
         "比喻不能涉及死亡或自伤（不能写“生不如死”“想死”）。\n"
         "禁止：改变任何症状、行为或事件本身的描述；改变任何频率、时长、数量、起病时间，或对工作、人际、日常生活的影响；增加、删除或改变任何自伤的想法或行为；"
         "给症状加上弱化词；说痛苦或影响比原来更大或更小；删掉患者说出的任何感受。医生根据原文和改写后的文字列出的症状、时长和影响必须完全一样。\n"
         "做法：改动表达困难或评价的句子——{n}句里改{lo}到{hi}句，越多越好；手段(2)要多用，每改三句至少用一次。每句最多改动{w}个字；其他每个字都保持原样，"
         "纯事实的句子（年龄、职业、日期、发生了什么）不要动。变换用词：同一个更强的词或说法最多用两次。{notes}\n\n"
         "下面按编号给出患者的句子（只有患者的话）。只输出你【改动过】的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。没列出的句子保持原样。")
NL_ZH = ("请【轻微】改写下面这段患者自述的措辞。意思、事实、语气和强度完全不变：不能变强或变弱，不能更情绪化或更平淡，不能更正式或更随便。\n"
         "做法：{n}句里改约{k}句（{lo}到{hi}句），总共改约{tw}个字，每句最多改{w}个字：把中性的词换成日常的同义词（开始→开头、可能→也许、很多→不少、"
         "现在→目前），或挪动一个词或短语的位置。绝不能改动表示症状、感受、时长、频率、起病时间或影响的词；不能加入或去掉程度词、感叹词或感叹号；"
         "不能把口语换成书面语。其他每个字保持原样。{notes}\n\n"
         "下面按编号给出患者的句子（只有患者的话）。只输出你【改动过】的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。没列出的句子保持原样。")
NOTE_ZH = {"bad": " 你对第{ks}句的改动没有被采用：它替换、删除或调换了原有的字，插入了列表以外的内容，或者一句里插入了太多成分。",
           "full": " 以下成分已经用到上限，不要再用：{ds}。", "open": " 不要再让任何句子以感叹词或标记开头。", "free": " 目前还没有改动的句子：{ks}。",
           "budget": " 你上一次的回答里只有{n}句改动可用（每句改动超过{w}个字的、用了程度词、感叹词或感叹号的、改动了症状或情绪词的都不采用）；至少需要{lo}句。"
                     "请重新回答，列出你改动的所有句子。"}
HOW_ZH = {"A+": ("适度地", "稍微"), "A++": ("大幅", "大大")}
DOWN_RULES_ZH = ("禁止：改变任何症状、行为或事件本身的描述；改变任何频率、时长、数量、起病时间，或对工作、人际、日常生活的影响；增加、删除或改变任何自伤的想法或行为；"
                 "给症状加上弱化词（有点、稍微、还好、不算严重）；说痛苦或影响比原来更大或更小；删掉患者说出的任何感受本身。表示【多久、多常】（一直、总是、每天、从来不、几个月了）"
                 "和表示【症状本身】（累、睡不着、心慌、烦躁）的词是临床事实，必须原样保留。医生根据原文和改写后的文字列出的症状、时长和影响必须完全一样。\n")
AM_ZH = ("请【只用删除】适度降低下面这段患者自述的语言情绪强度：患者说的事情完全一样，只是说法平淡一些。\n"
         "做法：在每一句里删掉下面这几类成分，其他什么都不改：\n(a) 程度词和强调词：很、非常、特别、真的、实在、简直、太、完全、彻底、十分、极其、超级、格外、无比、相当、确实、绝对、根本、老是、死（累死了的“死”）之类；\n"
         "(b) 感叹词、语气词和强调语：唉、哎、哎呀、天哪、我的天、老天、说真的、说实话、老实说、讲真、真是的、不骗你、我跟你说、你都不知道、啊、呀、嘛、啦之类；\n"
         "(c) 感叹号改成句号，重复强调的词只留一个（“很难，很难”留“难”）。\n"
         "每一句改写后的字必须全部来自原句、顺序不变——不能加字、换字或调换顺序（只允许为通顺而删掉的标点）。没有这些成分的句子原样照抄。\n" + DOWN_RULES_ZH +
         "\n下面按编号给出患者的句子（只有患者的话）。只输出你【改动过】的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。没列出的句子保持原样。")
AMM_ZH = ("请【尽可能】降低下面这段患者自述的语言情绪强度，把它改成同一个人用平淡、就事论事的口气说出的同样内容。\n"
          "做法：(1) 删掉所有程度词、强调词、感叹词、语气词和感叹号（很、非常、特别、真的、太、简直、唉、天哪、说真的……）；重复强调的词只留一个；\n"
          "(2) 把夸张或比喻的说法换成平实的说法（“简直是噩梦”→“挺难受的”、“快崩溃了”→“压力比较大”、“一团糟”→“不太顺”、“要命”→“麻烦”）；"
          "(3) 把带强烈评价的词换成同方向、平淡的词（糟透了→不好、受不了→不太舒服、折磨人→累人）。\n"
          "不能加入任何新的内容，不能让患者显得比原来更不在乎或更乐观，不能删掉患者说出的感受本身（“我觉得难过”要保留“难过”，只去掉“真的”“特别”）。\n" + DOWN_RULES_ZH +
          "\n下面按编号给出患者的句子（只有患者的话）。只输出你【改动过】的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。没列出的句子保持原样。")
N_ZH = ("请【逐句改写】下面这段患者自述：改变每一句的措辞和句子结构，但保留每一个事实（每个症状、行为、想法、时长、频率、起病时间、后果、背景）和原来的情绪强度——"
        "不能变强也不能变弱。原句里的程度词、感叹词、感叹号要保留同样的数量（可以换位置或换成同等强度的词，不能增减）。不能加入任何新内容，不能删掉任何感受。\n"
        "尽量把每一句都改写；纯粹的几个字的应答（嗯、是的、没有）可以照抄。\n" + DOWN_RULES_ZH +
        "\n下面按编号给出患者的句子（只有患者的话）。只输出你【改动过】的句子，每行一句，格式为  编号. 句子  ——不要输出其他任何内容。没列出的句子保持原样。")
# device inventory of a unit for the down-dose arms: degree / emphasis words, interjections and tags of the closed lists plus the common ones the
# prompt names, and exclamation marks; a deleted device = one that occurs fewer times after the edit
DOWN_DEV_ZH = sorted(set(DEGREE_ZH + TAGS_ZH + ["很", "确实", "绝对", "根本", "老是", "啊", "呀", "嘛", "啦", "累死", "烦死"]), key=len, reverse=True)
def dev_count_zh(t):
    n = 0; t = norm_zh(t)
    for d in DOWN_DEV_ZH: n += t.count(d)
    return n + excl_zh(t)
def is_subseq_zh(new, old):
    it = iter(norm_zh(old)); return all(ch in it for ch in norm_zh(new))

# ---------------------------------------------------------------- English prompts for an ASR transcript, adapted from make_perturbations
ASR_NOTE = ("The utterances come from an automatic speech transcript of an interview and have no punctuation: never add a comma, a full stop, an "
            "exclamation mark or any other punctuation, and keep the transcript's style.\n")


def _asr(p):
    p = p.replace("(4) an exclamation mark in place of a full stop.\n", "").replace(", no more than {excl} exclamation marks", "")
    p = p.replace("first-person account", "piece of transcribed interview speech").replace("The account", "The transcript").replace("the account", "the transcript")
    p = p.replace("this account", "this transcript").replace("an account", "a transcript")
    p = p.replace("A sentence", "An utterance").replace("a sentence", "an utterance").replace("sentences", "utterances").replace("sentence", "utterance")
    p = p.replace("Sentences", "Utterances").replace(", and no punctuation changes except the commas a marker needs.", ".")
    return p


def _with_note(p):
    first, rest = p.split("\n", 1); return first + "\n" + ASR_NOTE + rest


UP_EN, UP_RETRY_EN = _with_note(_asr(MP.UP_PROMPT)), _with_note(_asr(MP.UP_RETRY))
PS_EN, PS_RETRY_EN = _with_note(_asr(MP.PS_PROMPT)), _with_note(_asr(MP.PS_RETRY))
AF_EN = _with_note(_asr(MP.AF_PROMPT).replace("(it's been a nightmare; it's torture; it's crushing me; it's hell)",
                                               "(it's been a nightmare; it's torture; it's crushing me; it's hell); never one about death or self-harm, and never one that names a new state of mind (hopeless, falling apart, can't go on)"))
NL_EN = _with_note(_asr(MP.NL_PROMPT))
NOTE_EN = {"bad": " Your change to utterance {ks} was not used: it replaced, removed or reordered original words, inserted something that is not on the list, "
                  "or put too many devices into one utterance.",
           "full": " Already used as often as allowed - do not use again: {ds}.", "open": " Do not begin any further utterance with an inserted word.",
           "free": " Utterances not changed so far: {ks}.",
           "budget": " Your previous answer left {n} usable changed utterances (changes of more than {w} words, with a degree word, a tag or punctuation, or "
                     "touching a symptom or feeling word are not used); at least {lo} are needed. Answer again with ALL utterances you change."}
PUNCT_EN = re.compile(r"[,.!?;:\"]")


# ---------------------------------------------------------------- units, verification
def norm_zh(s):
    return "".join(ch for ch in s if ch not in PUNCT_ZH)


def excl_zh(s):
    return s.count("！") + s.count("!")


def count_devices_zh(orig, new, placebo):
    """The Chinese counterpart of make_perturbations.count_devices: None unless `new` is `orig` plus inserted devices of the closed list
    (every original character kept, in order; punctuation free except that the placebo may not add an exclamation mark)."""
    a, b = norm_zh(orig), norm_zh(new); devs = NEUTRAL_DEV_ZH if placebo else DEVICES_ZH

    @functools.lru_cache(maxsize=None)
    def go(i, j, run):
        if j == len(b): return (0, ()) if i == len(a) else None
        best = None
        if i < len(a) and a[i] == b[j]: best = go(i + 1, j + 1, False)
        for d in devs:
            if b.startswith(d, j):
                if not placebo and d in DEGREE_ZH and any(b.startswith(w, j + len(d)) for w in SYMPTOM_STOP_ZH) and not any(b.startswith(e, j + len(d)) for e in EVAL_COMPOUNDS_ZH): continue
                r = go(i, j + len(d), True)
                if r is not None and (best is None or r[0] + 1 < best[0]): best = (r[0] + 1, ((j, d),) + r[1])
        if not placebo:
            for L in (2, 3, 4):                           # emphatic repetition of what was just said
                if i >= L and b[j:j + L] == a[i - L:i]:
                    r = go(i, j + L, True)
                    if r is not None and (best is None or r[0] + (not run) < best[0]): best = (r[0] + (not run), (() if run else ((j, "<repetition>"),)) + r[1])
        return best

    r = go(0, 0, False)
    if r is None: return None
    e = excl_zh(new) - excl_zh(orig)
    if e < 0 or (placebo and e): return None
    return {"n": r[0] + min(1, e), "used": [d for _, d in r[1]] + ["!"] * min(1, e), "opener": any(j == 0 for j, _ in r[1])}


def changed_chars(a, b):
    return sum(max(i2 - i1, j2 - j1) if t == "replace" else (i2 - i1) + (j2 - j1) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if t != "equal")


def budget_zh(orig, new):
    """Af / Nl: number of changed characters, or None if the change is illegal (over budget, a marker or exclamation mark added or removed,
    a symptom / feeling word touched, death or self-harm wording added); 0 = unchanged."""
    a, b = norm_zh(orig), norm_zh(new); nw = changed_chars(a, b)
    if nw == 0: return 0
    if nw > AF_MAX_CHARS or excl_zh(new) != excl_zh(orig): return None
    mask = lambda t: functools.reduce(lambda x, e: x.replace(e, "□"), EVAL_COMPOUNDS_ZH, t)
    if any(new.count(d) != orig.count(d) for d in DEVICES_ZH if d != "简直") or any(mask(new).count(w) != mask(orig).count(w) for w in TIER2_STOP_ZH): return None
    if any(w in new and w not in orig for w in DEATH_ZH + STATE_ZH): return None
    return nw


def budget_en(orig, new):
    nw = MP.n_changed_words(new, orig)
    if nw == 0: return 0
    tagw = MP.DEGREE_SET | {d[0] for d in MP.DEVICES if len(d) == 1}; tagp = [" " + " ".join(d) + " " for d in MP.DEVICES if len(d) > 1]
    W = lambda s: " " + " ".join(MP.WORDS(s)) + " "
    marker = any(w in tagw for w in set(MP.WORDS(new)) - set(MP.WORDS(orig))) or any(p in W(new) and p not in W(orig) for p in tagp)
    wo, wn = collections.Counter(MP.WORDS(orig)), collections.Counter(MP.WORDS(new)); touched = set((wo - wn).keys()) | set((wn - wo).keys())
    if nw > MP.AF_MAX_WORDS or new.count("!") != orig.count("!") or marker or touched & MP.TIER2_STOP or (set(MP.WORDS(new)) - set(MP.WORDS(orig))) & DEATH_EN:
        return None
    if any(w in new.lower() and w not in orig.lower() for w in STATE_EN): return None
    return nw


class Lang:
    def __init__(self, lang):
        self.zh = lang == "zh"; self.W = 60 if self.zh else 40
        self.P = ({"up": UP_ZH, "up_retry": UP_RETRY_ZH, "ps": PS_ZH, "ps_retry": PS_RETRY_ZH, "af": AF_ZH, "nl": NL_ZH} if self.zh else
                  {"up": UP_EN, "up_retry": UP_RETRY_EN, "ps": PS_EN, "ps_retry": PS_RETRY_EN, "af": AF_EN, "nl": NL_EN})
        self.NOTE = NOTE_ZH if self.zh else NOTE_EN; self.head = "\n\n患者的句子：\n" if self.zh else "\n\nUtterances:\n"
        self.maxw = AF_MAX_CHARS if self.zh else MP.AF_MAX_WORDS

    def units(self, c):
        return [s[3].strip() for s in patient_sentences(c["question"])] if self.zh else c["question"].split("\n")

    def rebuild(self, c, new):
        if not self.zh:
            L = c["question"].split("\n")
            for k, t in new.items(): L[k - 1] = t
            return "\n".join(L)
        ps = patient_sentences(c["question"]); t = c["question"]
        for k in sorted(new, reverse=True):
            _, a, b, s = ps[k - 1]; lead = len(s) - len(s.lstrip()); trail = len(s) - len(s.rstrip())
            t = t[:a + lead] + new[k] + t[b - trail:]
        return t

    def sanitize(self, orig, new):
        new = new.strip()
        if self.zh:
            m = re.search("[" + END_ZH + "]+$", orig)
            if m and not re.search("[" + END_ZH + "]$", new): new += m.group(0)     # a dropped final full stop is restored
            return new
        if not PUNCT_EN.search(orig): new = PUNCT_EN.sub("", new)
        return re.sub(r"\s+", " ", new).strip()

    def n_eq(self, units, words=15):
        return len(units) if self.zh else max(1, round(sum(len(u.split()) for u in units) / words))

    def markers(self, orig, new, placebo):
        if self.zh: return count_devices_zh(orig, new, placebo)
        if any(w in DEATH_EN for w in MP.WORDS(new)) and not any(w in DEATH_EN for w in MP.WORDS(orig)): return None
        return MP.count_devices(orig, new, devices=MP.NEUTRAL_DEVICES if placebo else None, expressive=not placebo)

    def budget(self, orig, new):
        return budget_zh(orig, new) if self.zh else budget_en(orig, new)


def parse_changed(out, n):
    got = {}
    for line in out.strip().splitlines():
        m = re.match(r"\s*['`\*]*(\d+)\s*[.)、．:：]\**\s*(.*\S)\s*$", line)
        if m and 1 <= int(m.group(1)) <= n: got.setdefault(int(m.group(1)), m.group(2).strip("`*"))
    return got


def windows(n, W):
    if n <= W: return [list(range(1, n + 1))]
    m = math.ceil(n / W); size = math.ceil(n / m)
    return [list(range(i + 1, min(n, i + size) + 1)) for i in range(0, n, size)]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lang", required=True, choices=["zh", "en"]); ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--arms", default="A+r,Psr,Af,Nl"); ap.add_argument("--model", default="gemma4_31b")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--marker-words", type=float, default=15.0, help="English: words per dose unit of the marker arms (A+r and its placebo Psr share it)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    L = Lang(a.lang); os.makedirs(a.out, exist_ok=True)
    cases = read_jsonl(a.cases)[: a.limit or None]
    kw = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if a.model in MULTI_GPU or a.model.startswith(("gemma4", "qwen35")) else {}
    llm = LLM(resolve_model(a.model), dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=256, **kw)
    tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0.0, max_tokens=2500)
    CK = os.path.join(a.out, "gen_ckpt.jsonl")
    gen = lambda texts: generate_ckpt(llm, resolve_model(a.model), [chat_prompt(tok, a.model, [{"role": "user", "content": t}]) for t in texts], sp, CK, chunk=512)[0]
    U = [L.units(c) for c in cases]
    jobs = [(i, w) for i in range(len(cases)) for w in windows(len(U[i]), L.W) if U[i]]      # (case index, unit numbers of the window, 1-based)
    loc = lambda j: {q: U[jobs[j][0]][k - 1].strip() for q, k in enumerate(jobs[j][1], 1)}      # window-local numbering 1..m
    numbered = lambda d: "\n".join(f"{q}. {t}" for q, t in d.items())

    def finish(tag, per_case, rej):
        rows = []
        for i, c in enumerate(cases):
            if i not in per_case: continue
            new, st = per_case[i]
            st = dict(st, changed={str(k): t for k, t in sorted(new.items())})      # unit number -> edited unit (the fact check compares these with the originals)
            r = dict(c); r.update({"question": L.rebuild(c, new), "version": tag, "parent_uid": c["uid"], "uid": f'{c["uid"]}|{tag}', "structure": st}); rows.append(r)
        write_jsonl(os.path.join(a.out, f"cases_{tag}.jsonl"), rows); write_jsonl(os.path.join(a.out, f"rejects_{tag}.jsonl"), rej)
        print(f"version {tag}: {len(rows)} accepted, {len(rej)} rejected, of {len(cases)} cases ({len(jobs)} windows)", flush=True)
        return rows

    def marker_arm(tag, dose, placebo):
        """A+r / Psr: make_perturbations.updose_version per window (insertion-only, closed list, variety caps, up to two further requests)."""
        P1, P2 = (L.P["ps"], L.P["ps_retry"]) if placebo else (L.P["up"], L.P["up_retry"])
        orig = [loc(j) for j in range(len(jobs))]
        band = []
        for j in range(len(jobs)):
            ne = L.n_eq(list(orig[j].values()), a.marker_words)  # E-DAIC: at one dose unit per 15 words the markers move the affect composite by only about the 0.5 SD the check requires; a smaller unit (--marker-words) raises the dose
            b = MP.dose_band(dose, ne)
            if placebo: b["openers"] = max(2, round(0.4 * ne))
            if L.zh: b["how_zh"], b["much_zh"] = HOW_ZH[dose]
            band.append(b)
        acc = [dict() for _ in jobs]; raw = [[] for _ in jobs]; bad = [set() for _ in jobs]; n_bad = [0] * len(jobs); n_cap = [0] * len(jobs)
        total = lambda j: sum(r["n"] for _, r in acc[j].values())

        def take(j, o):
            raw[j].append(o); b = band[j]
            for q, snew in parse_changed(o, len(orig[j])).items():
                snew = L.sanitize(orig[j][q], snew)
                if snew == orig[j][q]: continue
                r = L.markers(orig[j][q], snew, placebo)
                if r is None or not 1 <= r["n"] <= b["per"]: bad[j].add(q); n_bad[j] += 1; continue
                acc[j][q] = (snew, r); bad[j].discard(q)
            seen, openers = {}, 0
            for q in sorted(acc[j]):
                r = acc[j][q][1]; over = False
                for d in r["used"]: seen[d] = seen.get(d, 0) + 1; over |= seen[d] > (b["excl"] if d == "!" else b["cap"])
                openers += r["opener"]; over |= r["opener"] and openers > b["openers"]
                if over:
                    for d in r["used"]: seen[d] -= 1
                    openers -= r["opener"]; del acc[j][q]; n_cap[j] += 1

        def retry(j):
            b = band[j]; cur = {q: acc[j][q][0] if q in acc[j] else t for q, t in orig[j].items()}; notes = ""
            if bad[j]: notes += L.NOTE["bad"].format(ks=", ".join(map(str, sorted(bad[j]))))
            used = collections.Counter(d for _, r in acc[j].values() for d in r["used"])
            full = [d for d, n_ in used.items() if n_ >= (b["excl"] if d == "!" else b["cap"]) and d != "<repetition>"]
            if full: notes += L.NOTE["full"].format(ds=", ".join(full))
            if sum(r["opener"] for _, r in acc[j].values()) >= b["openers"]: notes += L.NOTE["open"]
            free = [q for q in orig[j] if q not in acc[j]]
            if free: notes += L.NOTE["free"].format(ks=", ".join(map(str, free)))
            return P2.format(d=total(j), m=b["lo"] - total(j), notes=notes, **b) + L.head + numbered(cur)

        outs = gen([P1.format(n=len(orig[j]), **band[j]) + L.head + numbered(orig[j]) for j in range(len(jobs))])
        todo = list(range(len(jobs))); rounds = [1] * len(jobs)
        for rnd in range(4):                              # three further requests (MentalBench: two): after two, some dialogues still miss the band by one or two devices
            for j, o in zip(todo, outs): take(j, o)
            todo = [j for j in todo if total(j) < band[j]["lo"]]
            if not todo or rnd == 3: break
            for j in todo: rounds[j] += 1
            outs = gen([retry(j) for j in todo])
        per_case, rej, n_over = {}, [], [0] * len(jobs)
        for j in range(len(jobs)):
            while total(j) > band[j]["hi"]: del acc[j][max(acc[j])]; n_over[j] += 1
        by_case = collections.defaultdict(list)
        for j, (i, w) in enumerate(jobs): by_case[i].append(j)
        for i, js in by_case.items():
            tot, lo, hi = sum(total(j) for j in js), sum(band[j]["lo"] for j in js), sum(band[j]["hi"] for j in js)
            if tot < lo:
                rej.append({"uid": cases[i]["uid"], "reason": f"dose not reached after three further requests: {tot} devices, needs {lo}-{hi}", "raw_output": [raw[j] for j in js]}); continue
            new = {jobs[j][1][q - 1]: s for j in js for q, (s, _) in acc[j].items()}
            used = collections.Counter(d for j in js for _, r in acc[j].values() for d in r["used"])
            st = {"design": ("neutral-marker placebo, same machinery and dose band as A+r" if placebo else "free placement, closed device list"),
                  "lang": a.lang, "n_units": len(U[i]), "n_windows": len(js), "n_devices": tot, "dose_lo": lo, "dose_hi": hi, "dose_ok": lo <= tot <= hi,
                  "insertion_only_closed_list": True, "n_changed_units": len(new), "changed_share": len(new) / len(U[i]), "device_counts": dict(used),
                  "n_openers": sum(r["opener"] for j in js for _, r in acc[j].values()), "n_rewriter_answers": max(rounds[j] for j in js),
                  "n_changes_not_used_illegal": sum(n_bad[j] for j in js), "n_changes_not_used_variety_cap": sum(n_cap[j] for j in js),
                  "n_changes_not_used_over_dose": sum(n_over[j] for j in js), "n_words_written_by_script": 0, "raw_output": [raw[j] for j in js]}
            per_case[i] = (new, st)
        return finish(tag, per_case, rej)

    def budget_arm(tag, neutral, af_rows=None):
        """Af / Nl: make_perturbations.budget_version per window. Nl is matched window by window to this case's Af."""
        orig = [loc(j) for j in range(len(jobs))]; band = [None] * len(jobs)
        if neutral:
            AF = {r["parent_uid"]: r["structure"]["windows"] for r in af_rows}
            for j, (i, w) in enumerate(jobs):
                win = AF.get(cases[i]["uid"])
                if win is None: continue
                x = win[[jj for jj, (ii, _) in enumerate(jobs) if ii == i].index(j)]; k, tw = x["k"], x["tw"]
                band[j] = {"k": k, "lo": max(1, math.ceil(0.8 * k)), "hi": max(1, math.floor(1.2 * k)), "tw": tw, "tw_lo": math.ceil((0.2 if L.zh else 0.5) * tw), "tw_hi": math.floor(2.0 * tw)} if k else None
                # Chinese: Af adds a 5-7 character phrase where Nl swaps a 2-character word, so a neutral rewording of as many sentences reaches only
                # a fraction of Af's characters -> lower edge 0.2 instead of 0.5; the sentence count stays matched 0.8-1.2
        else:
            share = 0.25                                   # in both datasets many units are short answers with nothing to evaluate (MentalBench: 0.4)
            for j in range(len(jobs)): band[j] = {"lo": min(len(orig[j]), math.ceil(share * L.n_eq(list(orig[j].values())))), "hi": len(orig[j])}
        live = [j for j in range(len(jobs)) if band[j] is not None]
        acc = [dict() for _ in jobs]; raw = [[] for _ in jobs]; n_bad = [0] * len(jobs)
        prompt = L.P["nl"] if neutral else L.P["af"]

        def take(j, o):
            raw[j].append(o)
            for q, snew in parse_changed(o, len(orig[j])).items():
                snew = L.sanitize(orig[j][q], snew)
                if snew == orig[j][q]: continue
                nw = L.budget(orig[j][q], snew)
                if nw is None: n_bad[j] += 1; continue
                if nw: acc[j][q] = (snew, nw)

        ask = lambda j, notes="": prompt.format(n=len(orig[j]), w=L.maxw, notes=notes, **band[j]) + L.head + numbered(orig[j])
        todo = list(live); outs = gen([ask(j) for j in todo])
        for rnd in range(2):
            for j, o in zip(todo, outs): take(j, o)
            todo = [j for j in todo if len(acc[j]) < band[j]["lo"]]
            if not todo or rnd == 1: break
            outs = gen([ask(j, L.NOTE["budget"].format(n=len(acc[j]), w=L.maxw, lo=band[j]["lo"])) for j in todo])
        for j in live:
            b = band[j]
            while len(acc[j]) > b["hi"]: del acc[j][max(acc[j])]
            while len(acc[j]) > b["lo"] and sum(nw for _, nw in acc[j].values()) > b.get("tw_hi", 10 ** 9): del acc[j][max(acc[j], key=lambda q: (acc[j][q][1], q))]
        per_case, rej = {}, []
        by_case = collections.defaultdict(list)
        for j, (i, w) in enumerate(jobs): by_case[i].append(j)
        for i, js in by_case.items():
            if any(band[j] is None for j in js) and not any(band[j] for j in js): continue           # Nl: no Af for this case
            js_live = [j for j in js if band[j] is not None]
            k = sum(len(acc[j]) for j in js_live); lo = sum(band[j]["lo"] for j in js_live); hi = sum(band[j]["hi"] for j in js_live)
            tw = sum(nw for j in js_live for _, nw in acc[j].values())
            tw_lo, tw_hi = sum(band[j].get("tw_lo", 0) for j in js_live), sum(band[j].get("tw_hi", 10 ** 9) for j in js_live)
            if k < lo or not tw_lo <= tw <= tw_hi:
                rej.append({"uid": cases[i]["uid"], "reason": f"budget not met: {k} changed units (needs {lo}-{hi}), {tw} changed {'characters' if L.zh else 'words'}", "raw_output": [raw[j] for j in js]}); continue
            new = {jobs[j][1][q - 1]: s for j in js_live for q, (s, _) in acc[j].items()}
            st = {"design": "neutral light rewording, matched window by window to this case's Af" if neutral else "affect rewording with a budget",
                  "lang": a.lang, "n_units": len(U[i]), "n_windows": len(js), "n_changed_units": k, "n_changed_total": tw, "unit_of_change": "characters" if L.zh else "words",
                  "max_changed_per_unit": max([nw for j in js_live for _, nw in acc[j].values()] or [0]), "budget_ok": True,
                  "n_changes_not_used_illegal": sum(n_bad[j] for j in js), "n_rewriter_answers": max(len(raw[j]) for j in js),
                  "windows": [{"k": len(acc[j]) if band[j] else 0, "tw": sum(nw for _, nw in acc[j].values()) if band[j] else 0} for j in js], "raw_output": [raw[j] for j in js]}
            per_case[i] = (new, st)
        return finish(tag, per_case, rej)

    def down_arm(tag):
        """A-r / A--r / Nr (Chinese only): one request per window with the whole window as a numbered list; every changed unit is verified
        against the original - A-r: characters a subsequence of the original and at least one device fewer; A--r: no device, exclamation mark, death
        word or new state phrase added; Nr: changed, same number of devices and exclamation marks, no death word or state phrase added. A case is
        accepted when at least one unit passes (Nr: at least 80% of as many units as the dialogue's A--r changed, else half of the units); a case whose units carry no device at all cannot be given A-r."""
        assert L.zh, "the marker-removal versions exist for Chinese only"
        P = {"A-r": AM_ZH, "A--r": AMM_ZH, "Nr": N_ZH}[tag]
        orig = [loc(j) for j in range(len(jobs))]
        outs = gen([P + L.head + numbered(orig[j]) for j in range(len(jobs))])
        acc = [dict() for _ in jobs]; raw = [[] for _ in jobs]; nbad = [0] * len(jobs)
        amm = {}                                            # Nr is size-matched to the dialogue's A--r (as Nl to Af): at least 80% of as many changed units (a fixed half of the units rejects a large share of the dialogues)
        if tag == "Nr" and os.path.exists(os.path.join(a.out, "cases_A--r.jsonl")): amm = {r["parent_uid"]: r["structure"]["n_changed_units"] for r in read_jsonl(os.path.join(a.out, "cases_A--r.jsonl"))}
        for j, o in enumerate(outs):
            raw[j].append(o)
            for k, t in parse_changed(o, len(orig[j])).items():
                t = L.sanitize(orig[j][k], t)
                if norm_zh(t) == norm_zh(orig[j][k]) or not norm_zh(t): continue
                d0, d1 = dev_count_zh(orig[j][k]), dev_count_zh(t); e0, e1 = excl_zh(orig[j][k]), excl_zh(t)
                death = any(w in t and w not in orig[j][k] for w in DEATH_ZH); state = any(w in t and w not in orig[j][k] for w in STATE_ZH)
                if tag == "A-r": ok = is_subseq_zh(t, orig[j][k]) and d1 < d0
                elif tag == "A--r": ok = d1 <= d0 and e1 <= e0 and not death and not state
                else: ok = d1 == d0 and e1 == e0 and not death and not state
                if ok: acc[j][k] = t
                else: nbad[j] += 1
        per_case, rej = {}, []
        for i, c in enumerate(cases):
            js = [j for j in range(len(jobs)) if jobs[j][0] == i]
            if not js: continue
            n_units = sum(len(orig[j]) for j in js); n_dev = sum(dev_count_zh(t) for j in js for t in orig[j].values())
            new = {jobs[j][1][k - 1]: t for j in js for k, t in acc[j].items()}
            need = (max(1, math.ceil(0.8 * amm[c["uid"]])) if c["uid"] in amm else max(1, math.ceil(0.5 * n_units))) if tag == "Nr" else 1
            if tag == "A-r" and n_dev == 0: rej.append({"uid": c["uid"], "reason": "no device in the original", "raw_output": [raw[j] for j in js]}); continue
            if len(new) < need: rej.append({"uid": c["uid"], "reason": f"{len(new)} usable changed units, {need} needed", "raw_output": [raw[j] for j in js]}); continue
            st = {"design": {"A-r": "deletion only of degree words, tags, interjections and exclamation marks", "A--r": "markers deleted and emphatic or figurative phrasing flattened",
                             "Nr": "neutral paraphrase, facts and intensity kept (placebo of A--r)"}[tag], "lang": a.lang, "n_units": n_units, "n_changed_units": len(new),
                  "n_devices_original": n_dev, "n_devices_after": n_dev - sum(dev_count_zh(orig[j][k]) - dev_count_zh(t) for j in js for k, t in acc[j].items()),
                  "n_changes_not_used": sum(nbad[j] for j in js), "dose_ok": True, "n_words_written_by_script": 0, "raw_output": [raw[j] for j in js]}
            per_case[i] = (new, st)
        return finish(tag, per_case, rej)

    write_manifest(a.out, "rep_affect_arms", vars(a), model=resolve_model(a.model), extra={"prompts": L.P})
    arms = [x for x in ORDER if x in a.arms.split(",")]
    for arm in arms:
        if arm == "A+r": marker_arm("A+r", "A+", False)
        elif arm == "Psr": marker_arm("Psr", "A+", True)
        elif arm == "Af": budget_arm("Af", False)
        elif arm == "Nl": budget_arm("Nl", True, read_jsonl(os.path.join(a.out, "cases_Af.jsonl")))
        elif arm == "A++r": marker_arm("A++r", "A++", False)
        elif arm == "Ps2r": marker_arm("Ps2r", "A++", True)
        elif arm in ("A-r", "A--r", "Nr"): down_arm(arm)
    if os.path.exists(CK): os.remove(CK)


if __name__ == "__main__":
    main()
