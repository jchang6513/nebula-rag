"""書籍 txt → 資料檔（一章一則筆記）。用法：python -m server.books <書.txt> [data/books.json]

目前針對「哈利波特 1–7 英文版」合輯：每集以「N.書名.txt」一行開頭，章節標記格式各集不同
（CHAPTER ONE、CHAPTER SIX - THE PORTKEY、- CHAPTER ONE -、Chapter 5: Title、Chapter Five 加下一行標題）。
第 2 集是 OCR 掃描，夾著頁碼與零碎符號；有些章節標記辨識壞了，那一章會併進前一章。
書有著作權：輸出只放 data/（不進 git），只供本機使用。
"""
import json
import re
import sys
from pathlib import Path

# 台灣皇冠版書名，當作領域（theme）的命名依據
ZH = {1: "神秘的魔法石", 2: "消失的密室", 3: "阿茲卡班的逃犯", 4: "火盃的考驗",
      5: "鳳凰會的密令", 6: "混血王子的背叛", 7: "死神的聖物"}

SAMPLES = ["誰殺了鄧不利多", "分靈體有哪些", "哈利額頭的疤痕怎麼來的", "海格養過什麼動物",
           "石內卜到底站在哪一邊", "魁地奇怎麼玩", "妙麗為什麼會被叫泥巴種", "什麼是死神的聖物"]

# OCR 讀壞、無法還原的章名（第 2 集），依章號改回正確書名
FIX = {(2, 4): "At Flourish and Blotts", (2, 9): "The Writing on the Wall", (2, 11): "The Dueling Club"}
MAX_CHARS = 40000  # 缺章節標記而黏在一起的章，超過這個長度就在段落邊界平均拆開

# 譯名表：台灣皇冠版譯名（加幾個常見的中國大陸譯名）→ 英文原文；搜尋時補在問題後面
GLOSSARY = {
    # 人物
    "哈利": "Harry", "波特": "Potter", "榮恩": "Ron", "妙麗": "Hermione", "鄧不利多": "Dumbledore", "石內卜": "Snape",
    "佛地魔": "Voldemort", "那個人": "You-Know-Who", "海格": "Hagrid", "馬份": "Malfoy", "跩哥": "Draco",
    "天狼星": "Sirius", "布萊克": "Black", "路平": "Lupin", "麥教授": "McGonagall", "麥米奈娃": "McGonagall",
    "奎若": "Quirrell", "洛哈": "Lockhart", "穆敵": "Moody", "瘋眼": "Mad-Eye", "史拉轟": "Slughorn",
    "恩不里居": "Umbridge", "金妮": "Ginny", "衛斯理": "Weasley", "弗雷": "Fred", "喬治": "George", "派西": "Percy",
    "比爾": "Bill", "查理": "Charlie", "奈威": "Neville", "露娜": "Luna", "張秋": "Cho", "西追": "Cedric",
    "克魯": "Krum", "花兒": "Fleur", "多比": "Dobby", "怪角": "Kreacher", "眨眨": "Winky", "巴嘴": "Buckbeak",
    "嘿美": "Hedwig", "斑斑": "Scabbers", "蟲尾": "Wormtail", "佩迪魯": "Pettigrew", "貝拉": "Bellatrix",
    "雷斯壯": "Lestrange", "葛林戴華德": "Grindelwald", "阿不福思": "Aberforth", "東施": "Tonks", "金利": "Kingsley",
    "謝諾菲留斯": "Xenophilius", "奧利凡德": "Ollivander", "湯姆瑞斗": "Tom Riddle", "瑞斗": "Riddle",
    "德思禮": "Dursley", "威農": "Vernon", "佩妮": "Petunia", "達力": "Dudley", "莉莉": "Lily", "詹姆": "James",
    "費區": "Filch", "皮皮鬼": "Peeves", "差點沒頭的尼克": "Nearly Headless Nick", "哭哭啼啼的麥朵": "Moaning Myrtle",
    "崔老妮": "Trelawney", "芽菜": "Sprout", "孚立維": "Flitwick", "卡卡夫": "Karkaroff", "美心": "Maxime",
    "柯林": "Colin", "莉塔": "Rita Skeeter", "柯羅奇": "Crouch", "貝漫": "Bagman", "拉環": "Griphook",
    "娜吉妮": "Nagini", "佛客使": "Fawkes", "蘿蔔": "Norbert", "毛毛": "Fluffy", "阿辣哥": "Aragog", "牙牙": "Fang",
    "仙安": "Firenze", "呱啦": "Grawp", "史萊哲林": "Slytherin", "葛來分多": "Gryffindor", "雷文克勞": "Ravenclaw",
    "赫夫帕夫": "Hufflepuff", "鄧布利多": "Dumbledore", "斯內普": "Snape", "伏地魔": "Voldemort", "赫敏": "Hermione",
    "羅恩": "Ron", "馬爾福": "Malfoy",
    # 地點
    "霍格華茲": "Hogwarts", "斜角巷": "Diagon Alley", "活米村": "Hogsmeade", "三根掃帚": "Three Broomsticks",
    "古靈閣": "Gringotts", "禁忌森林": "Forbidden Forest", "渾拚柳": "Whomping Willow", "尖叫屋": "Shrieking Shack",
    "王十字": "King's Cross", "九又四分之三月台": "Platform Nine and Three-Quarters", "阿茲卡班": "Azkaban",
    "魔法部": "Ministry of Magic", "聖蒙果": "St Mungo's", "水蠟樹街": "Privet Drive", "洞穴屋": "Burrow",
    "古里某街": "Grimmauld Place", "高錐客洞": "Godric's Hollow", "貝殼小屋": "Shell Cottage", "馬份莊園": "Malfoy Manor",
    "密室": "Chamber of Secrets", "神秘部門": "Department of Mysteries", "萬應室": "Room of Requirement",
    # 物品、魔法、名詞
    "魁地奇": "Quidditch", "金探子": "Snitch", "搏格": "Bludger", "快浮": "Quaffle", "分靈體": "Horcrux",
    "魂器": "Horcrux", "死神的聖物": "Deathly Hallows", "死亡聖器": "Deathly Hallows", "接骨木魔杖": "Elder Wand",
    "復活石": "Resurrection Stone", "隱形斗篷": "Invisibility Cloak", "魔法石": "Sorcerer's Stone",
    "催狂魔": "Dementor", "攝魂怪": "Dementor", "護法": "Patronus", "食死人": "Death Eater", "鳳凰會": "Order of the Phoenix",
    "混血王子": "Half-Blood Prince", "火盃": "Goblet of Fire", "三巫鬥法": "Triwizard Tournament", "儲思盆": "Pensieve",
    "劫盜地圖": "Marauder's Map", "變身水": "Polyjuice Potion", "索命咒": "Killing Curse", "啊哇呾喀呾啦": "Avada Kedavra",
    "泥巴種": "Mudblood", "麻瓜": "Muggle", "爆竹": "Squib", "家庭小精靈": "house-elf", "蛇妖": "Basilisk",
    "鳳凰": "phoenix", "狼人": "werewolf", "化獸師": "Animagus", "時光器": "Time-Turner", "吼叫信": "Howler",
    "分類帽": "Sorting Hat", "疤痕": "scar", "疤": "scar", "魔杖": "wand", "預言": "prophecy", "葛來分多的寶劍": "Sword of Gryffindor",
    "鄧不利多的軍隊": "Dumbledore's Army", "不可破的誓言": "Unbreakable Vow", "福來福喜": "Felix Felicis",
    "鎖心術": "Occlumency", "破心術": "Legilimency", "蠻橫咒": "Imperius Curse", "酷刑咒": "Cruciatus Curse",
    "龍": "dragon", "巨人": "giant", "人馬": "centaur", "妖精": "goblin", "鷹馬": "hippogriff",
}

_BOOK = re.compile(r"^(\d)\.\s*(Harry Potter.*?)\.txt$")
_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
          "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40}
# 長的放前面：否則 fourteen 會先被 four 吃掉，留下「teen」
_NUM = r"(?:thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|eleven|twelve|twenty|thirty|forty|" \
       r"one|two|three|four|five|six|seven|eight|nine|ten)(?:[- ]\w+)?|\d+|(?:\w ){2,}\w"  # 最後一項是 OCR 拆開的「F I v E」

# 章節標記：整行是「chapter＋章號」，後面可接「- 標題」「: 標題」；內文裡以 chapter 開頭的句子（chapter sixteen, Ivor…）不算
_CHAP = re.compile(rf"^-?\s*(?:chapter\s*(?:{_NUM})(?:\s*[-:].*|\s*-?)|epilogue)\s*$", re.I)

def _number(mark: str) -> int | None:
    """章節標記裡的章號：數字、英文數字（含 OCR 拆開的 F I v E）。"""
    s = re.sub(r"^\W*chapter\s*", "", mark, flags=re.I).lower()
    if m := re.match(r"\d+", s):
        return int(m.group())
    s = re.split(r"\s*[-:]\s+|\s+-\s*|:", s)[0]
    if re.fullmatch(r"(?:\w ){2,}\w", s):
        s = s.replace(" ", "")
    parts = re.split(r"[- ]", s.strip())
    n = _TENS.get(parts[0], 0)
    rest = parts[1:] if n else parts
    if rest and rest[0] in _WORDS:
        n += _WORDS.index(rest[0]) + 1
    return n or None


def _decode(raw: bytes) -> str:
    for enc in ("utf-8", "gb18030", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def _noise(line: str) -> bool:
    """OCR 留下的頁碼與碎片：很短且幾乎沒有字母，例如「* 44」「4 ",3」「I」。"""
    return len(line) <= 6 and len(re.findall(r"[A-Za-z]", line)) <= 1


def _cap(s: str) -> str:
    """全大寫標題轉成首字大寫；str.title() 會把 DOBBY'S 變成 Dobby'S，所以逐字處理。"""
    s = re.sub(r"\s+", " ", s).strip(" -:")
    return " ".join(w[:1].upper() + w[1:].lower() for w in s.split()) if s.isupper() or s.islower() else s


def _titleish(s: str) -> bool:
    return bool(s) and len(s) < 60 and not re.search(r"[.?!\"“”]|^['‘’]", s)  # 字中的撇號（Dobby's）可以


def _title(mark: str, nxt: list[str]) -> tuple[str, int]:
    """章節標題：標記同一行的「- 標題」「: 標題」，否則用下一行；第 5 集的章名常斷成兩行，
    例如「Number Twelve,／Grimmauld Place」，第二行也短而且不像句子就接起來。回傳 (標題, 用掉幾行)。"""
    if mark.lower().startswith("epilogue"):
        return "Epilogue", 0
    rest = re.sub(rf"^chapter\s*(?:{_NUM})?\s*", "", mark.strip(" -"), flags=re.I).strip(" -:")
    if rest and not re.fullmatch(_NUM, rest, re.I):
        return _cap(rest), 0
    if nxt and _titleish(nxt[0]):
        if len(nxt) > 1 and _titleish(nxt[1]) and nxt[1][:1].isupper() and nxt[1].isupper() == nxt[0].isupper():
            return _cap(f"{nxt[0]} {nxt[1]}"), 2
        return _cap(nxt[0]), 1
    return "", 0


def _split(paras: list[str]) -> list[list[str]]:
    """過長的章在段落邊界平均拆成幾份。"""
    total = sum(map(len, paras))
    k = -(-total // MAX_CHARS)
    if k <= 1:
        return [paras]
    out, cur, acc = [], [], 0
    for p in paras:
        cur.append(p)
        acc += len(p)
        if acc >= total * (len(out) + 1) / k and len(out) < k - 1:
            out.append(cur)
            cur = []
    return out + [cur] if cur else out


def _unwrap(lines: list[str]) -> list[str]:
    """把句子中間的硬換行接回去（第 7 集約一半的行是這樣）：上一行沒有句末標點、下一行以小寫開頭。"""
    out = []
    for l in lines:
        prev = out[-1] if out else ""
        # 章名（全大寫）與章節標記不接：第 2 集 OCR 吃掉章首大字，正文第一行常以小寫開頭
        if prev and re.match(r"[a-z]", l) and not re.search(r"[.!?\"”’':;]\s*$", prev) \
                and not prev.isupper() and not _CHAP.match(prev):
            out[-1] += " " + l
        else:
            out.append(l)
    return out


def parse(text: str) -> list[dict]:
    lines = [l.strip("　 \t\r") for l in text.splitlines()]
    starts = [(i, int(m.group(1))) for i, l in enumerate(lines) if (m := _BOOK.match(l))]
    notes = []
    for k, (s, bn) in enumerate(starts):
        body = [l for l in lines[s + 1: starts[k + 1][0] if k + 1 < len(starts) else len(lines)] if l and not _noise(l)]
        body = _unwrap(body)
        # 目錄（例如第 6 集的 Chapter List）：連續的章節標記，只留最後一個之後才是正文
        marks = [i for i, l in enumerate(body) if _CHAP.match(l) and not l.lower().startswith("chapter list")]
        marks = [i for i in marks if not (i + 1 < len(body) and _CHAP.match(body[i + 1]))]
        last = 0
        for j, m in enumerate(marks):
            end = marks[j + 1] if j + 1 < len(marks) else len(body)
            title, used = _title(body[m], body[m + 1: min(m + 3, end)])
            paras = body[m + 1 + used: end]
            if sum(map(len, paras)) < 500:  # 殘留的目錄或空章
                continue
            # 章號以標記上的為準（缺標記的章才看得出來），讀不到就接續上一章
            num = 99 if body[m].lower().startswith("epilogue") else (_number(body[m]) or last + 1)
            num = num if num > last else last + 1
            last = num
            title = FIX.get((bn, num), title)
            parts = _split(paras)
            for k, ps in enumerate(parts):
                tag = f"（{k + 1}/{len(parts)}）" if len(parts) > 1 else ""
                cid = f"b{bn}c{num:02d}" + (f"p{k + 1}" if len(parts) > 1 else "")
                label = "Epilogue" if num == 99 else f"{bn}-{num:02d} {title}".strip()
                notes.append({"book": bn, "id": cid, "title": f"{label}{tag}",
                              "theme": f"第{bn}集 {ZH.get(bn, '')}".strip(), "topic": "",
                              "text": "\n".join(ps)})
    for x in notes:
        x.pop("book")
    return notes


def main(src: str, dst: str = "data/books.json"):
    notes = parse(_decode(Path(src).read_bytes()))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps({"notes": notes, "samples": SAMPLES, "glossary": GLOSSARY}, ensure_ascii=False), encoding="utf-8")
    by = {}
    for x in notes:
        by.setdefault(x["theme"], []).append(len(x["text"]))
    for t, ls in by.items():
        print(f"  {t}：{len(ls)} 章，{sum(ls):,} 字元（最長一章 {max(ls):,}）")
    print(f"{len(notes)} 章 → {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
