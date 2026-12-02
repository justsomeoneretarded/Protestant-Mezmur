"""Resolve song title and artist in both Ge'ez script and romanized Latin."""
import re
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from .geez import ETHIOPIC, ethiopic_share, fold, has_ethiopic, latin_key, romanize, skeleton

SEPARATORS = re.compile(r"\s*(?://+|\|+|\s[-–—]\s|_{1,}|\s*[•·]\s*|\[|\]|\(|\)|\{|\}|:)\s*")
JUNK = re.compile(
    r"\b(official|music|video|audio|lyrics?|lyric|new|mezmur|mezmure|song|songs|protestant|amharic|ethiopian|"
    r"gospel|worship|live|hd|4k|mp3|m4a|full|album|cover|clip|retouched|by|remix|instrumental|karaoke|"
    r"\d{2,3}k?bps|\(\d+\)|official\s+channel)\b", re.I)
AM_JUNK = re.compile(r"(አዲስ\s+መዝሙር|መዝሙር|ግጥም|ዘማሪት?|ዘማሪ|ሙሉ\s+አልበም|አልበም|ቪዲዮ|ኦፊሻል)")
LEADING_NUMBER = re.compile(r"^\s*\d{1,3}\s*[.)\-_]\s*")
YEAR = re.compile(r"\b(19|20)\d{2}\b|\b\d{4}\b")


def similar(a, b):
    """Similarity of two names that may be in different scripts or spellings (0..1)."""
    ka, kb = latin_key(a), latin_key(b)
    if not ka or not kb:
        return 0.0
    full = SequenceMatcher(None, ka, kb).ratio()
    sa, sb = skeleton(a), skeleton(b)
    skel = SequenceMatcher(None, sa, sb).ratio() if sa and sb else 0.0
    return max(full, 0.9 * skel)


NAME_FILLER = {"official", "music", "mezmur", "mezmurs", "gospel", "worship", "singer", "tv", "channel", "media",
               "production", "productions", "records", "entertainment", "ministry", "ministries", "lyrics", "topic",
               "song", "songs", "new", "hd", "the", "and", "&", "-", "|", "ዘማሪ", "ዘማሪት", "መዝሙር", "መዝሙሮች"}


def _word_match(a, b):
    """Same name word, allowing spelling variants and short forms (Dagi ~ Dagmawi, Yishak ~ Yisihak)."""
    if SequenceMatcher(None, a, b).ratio() >= 0.8:
        return True
    short, long_ = sorted((a, b), key=len)
    return len(short) >= 3 and long_.startswith(short[:3]) and len(short) <= 5


def same_person_name(candidate, *names):
    """True when ``candidate`` mentions this artist: every word of one of ``names`` appears in it (any
    script, spelling variants and short forms allowed). Extra words are fine ('Dagmawi Tilahun Official',
    'Dagi Tilahun - Topic', 'Dagi Tilahun | New Mezmur'); a different person sharing one name is not
    ('Tilahun Gessesse' is not 'Dagi Tilahun')."""
    cand_words = [w for w in re.split(r"[\s/|,()\-–—:]+", str(candidate)) if w]
    cand_keys = [latin_key(w) for w in cand_words if w.lower() not in NAME_FILLER and latin_key(w)]
    for name in names:
        words = [latin_key(w) for w in str(name or "").split() if latin_key(w) and w.lower() not in NAME_FILLER]
        if not words:
            continue
        used, ok = set(), True
        for w in words:
            hit = next((i for i, c in enumerate(cand_keys) if i not in used and _word_match(w, c)), None)
            if hit is None:
                ok = False
                break
            used.add(hit)
        if ok:
            return True
    return False


PLACEHOLDERS = {
    "unknown", "unknow", "unknownartist", "unknowartist", "artistunknown",
    "unknowntitle", "unknowtitle", "titleunknown", "unknowntrack", "unknownsong",
    "unknownalbum", "unknownsinger", "untitled", "na", "none", "null", "undefined",
    "notavailable", "notspecified",
}
# Source-channel branding, not a singer or a song. Match only at the start of a field.
CHANNEL_BRANDS = ("ተወዳጁ የደስታዬ እልልታ", "Tewedaju Yedestaye Ellta",
                  "Tewedaju Yedestayaye Eleleta", "Yedestayaye Eleleta",
                  "Yedestayeeye Eleleta", "Yedestayaeye Eleleta", "Yedestaye Ellta",
                  "የደስታዬ እልልታዎች", "የደስታዬ እልልታ")


def is_placeholder(value):
    text = str(value or "").strip()
    key = re.sub(r"[\s_<>\[\](){}./-]+", "", text).casefold()
    return not text or key in PLACEHOLDERS


def clean_name(value):
    """Discard missing markers and known channel prefixes, not legitimate 'Unknown Road' titles."""
    text = str(value or "")
    if is_placeholder(text):
        return ""
    text = re.sub(r"[<\[({]\s*(?:unknown|unknow)(?:[ _-]+(?:artist|title|album|singer))?\s*[>\])}]",
                  " ", text, flags=re.I)
    text = text.strip(" <>[](){}|:;-–—")
    for brand in CHANNEL_BRANDS:
        n = len(brand.split())
        words = list(re.finditer(r"[^\W_]+", text))
        if len(words) < n:
            continue
        prefix = text[words[0].start():words[n - 1].end()]
        if fold(prefix) == fold(brand) or similar(prefix, brand) >= 0.90:
            text = text[words[n - 1].end():].lstrip(" <>[](){}|:;-–—_/")
            break
    text = re.sub(r"^(?:unknown|unknow)(?:[ _]+artist)?\s*[-|:/]+\s*", "", text, flags=re.I)
    text = tidy_name(text)
    return "" if is_placeholder(text) else text


def artist_mentions(text, artists):
    """Find bounded artist aliases inside filename/title fields, preserving the remaining title."""
    words = list(re.finditer(r"[^\W\d_]+", text))
    hits = []
    for artist in artists:
        for alias in [artist.get("latin", ""), artist.get("amharic", ""), *artist.get("aliases", [])]:
            n = len(alias.split())
            if n < 2:
                continue
            for i in range(len(words) - n + 1):
                start, end = words[i].start(), words[i + n - 1].end()
                span = text[start:end]
                if fold(span) == fold(alias) or similar(span, alias) >= 0.90:
                    hits.append((start, end, artist))
    return hits


def without_artist(text, artists):
    for start, end, _ in sorted(artist_mentions(text, artists), reverse=True, key=lambda h: (h[0], h[1])):
        text = text[:start] + " " * (end - start) + text[end:]
    return strip_junk(text)


def search_record(record):
    """Use clean song/artist fields everywhere queries are constructed; leave the caller untouched."""
    record = finalize(dict(record))
    for key in ("title_am", "title_latin", "artist_am", "artist_latin"):
        record[key] = strip_junk(record.get(key, ""))
    artist = {"latin": record["artist_latin"], "amharic": record["artist_am"]}
    for key in ("title_am", "title_latin"):
        record[key] = without_artist(record[key], [artist])
    return record


def strip_junk(text):
    text = re.sub(r"https?://\S+|t\.me/\S+|@\w+|#\w+", " ", clean_name(text))
    text = re.sub(r"(?i)\b(?:www\.)?[a-z0-9-]+\.(?:com|org|net|info|tv)\b(?:/\S*)?", " ", text)
    text = re.sub(r"(?i)\b(join|subscribe|follow)\b.*$", " ", text)  # 'Join us ...' tails in captions
    text = re.sub(r"(ቻናላችንን|ቴሌግራም|ይቀላቀሉ|ተቀላቀሉ|ሰብስክራይብ).*$", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", " ", text)
    text = LEADING_NUMBER.sub("", text)
    text = re.sub(r"\.(mp3|m4a|ogg|opus|wav|flac|aac)$", "", text, flags=re.I)
    text = YEAR.sub(" ", text)
    if has_ethiopic(text):
        text = AM_JUNK.sub(" ", text)
    text = JUNK.sub(" ", text)
    return clean_name(" ".join(text.replace("_", " ").split()).strip(" -–—.,/|:"))


def pieces(*texts):
    out = []
    for text in texts:
        if not text:
            continue
        # Underscores usually separate filename words, not whole artist/title fields.
        for part in SEPARATORS.split(clean_name(str(text).replace("_", " "))):
            part = strip_junk(part)
            runs = re.split(r"(?<=[A-Za-z])\s*(?=[ሀ-፿])|(?<=[ሀ-፿])\s*(?=[A-Za-z])", part)
            for run in runs:
                run = strip_junk(run)
                if (len(re.findall(r"[^\W\d_]", run)) >= 2
                        and run.lower() not in {p.lower() for p in out}):
                    out.append(run)
    return out


def load_artists(path=None):
    path = Path(path or Path(__file__).resolve().parent.parent / "data" / "artists.yaml")
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("artists", [])


def known_artist(name, artists):
    best, score = None, 0.0
    for artist in artists:
        for alias in [artist.get("latin", ""), artist.get("amharic", "")] + artist.get("aliases", []):
            if alias:
                s = 1.0 if fold(alias) == fold(name) else similar(alias, name)
                if s > score:
                    best, score = artist, s
    return best if score >= 0.86 else None


def resolve(info, artists=None):
    """Combine Telegram/ID3 fields into a structured name record.

    info keys used: title, performer, caption, filename, tags (dict of ID3/MP4 tags).
    """
    artists = load_artists() if artists is None else artists
    tags = info.get("tags") or {}
    caption_lines = [l for l in (info.get("caption") or "").splitlines() if l.strip()]
    singer_hint = ""
    for line in caption_lines:
        m = re.search(r"ዘማሪት?\s*[:፡]?\s*([ሀ-፿ ]{3,40})", line)
        if m:
            singer_hint = strip_junk(m.group(1))
    performers = [strip_junk(value) for value in
                  (info.get("performer"), tags.get("artist"), tags.get("album_artist"))]
    performer = next((value for value in performers if value), "")
    parts = pieces(info.get("title"), tags.get("title"), info.get("filename"), *caption_lines[:3])
    record = {"title_am": "", "title_latin": "", "artist_am": "", "artist_latin": "", "evidence": parts}

    artist_names = [n for n in [performer, singer_hint] if n]
    identified = next((known_artist(n, artists) for n in artist_names if known_artist(n, artists)), None)
    if not identified:
        identified = next((hit[2] for p in parts for hit in artist_mentions(p, artists)), None)
    if identified:
        artist_names = [identified.get("amharic", ""), identified.get("latin", "")]
        artist_names = [n for n in artist_names if n]
    for part in parts:
        for name in list(artist_names):
            if part not in artist_names and similar(part, name) >= 0.72:
                artist_names.append(part)
    for name in artist_names:
        if has_ethiopic(name) and ethiopic_share(name) > 0.6:
            record["artist_am"] = record["artist_am"] or name
        elif name:
            record["artist_latin"] = record["artist_latin"] or name
    singer = identified or {"amharic": record["artist_am"], "latin": record["artist_latin"]}
    title_parts = [without_artist(p, [singer]) for p in parts]
    title_parts = [p for p in title_parts if p and p not in artist_names
                   and not any(similar(p, a) >= 0.72 for a in artist_names)]
    am_titles = [p for p in title_parts if ethiopic_share(p) > 0.6]
    latin_titles = [p for p in title_parts if ethiopic_share(p) < 0.2]
    if am_titles:
        record["title_am"] = am_titles[0]
        match = max(latin_titles, key=lambda p: similar(p, am_titles[0]), default="")
        if match and similar(match, am_titles[0]) >= 0.5:
            record["title_latin"] = match
    elif latin_titles:
        record["title_latin"] = latin_titles[0]
    known = known_artist(record["artist_am"] or record["artist_latin"], artists) if artist_names else None
    if known:
        record["artist_am"] = known.get("amharic") or record["artist_am"]
        record["artist_latin"] = known.get("latin") or record["artist_latin"]
        record["artist_known"] = True
    return finalize(record, artists=artists)


def tidy_name(value):
    """Drop separators and stray words left at either end of a name ('Agegnehu Yideg | በ', '- Title')."""
    value = str(value or "")
    for _ in range(3):
        before = value
        value = re.sub(r"\s*[|/\\\-–—:,•·]+\s*\S{0,2}\s*$", "", value)          # '... | በ', '... -'
        value = re.sub(r"^\s*\S{0,2}\s*[|/\\\-–—:,•·]+\s*", "", value)          # 'በ | ...'
        value = re.sub(r"\s+(በ|by|By|ft\.?|feat\.?)\s*$", "", value)              # trailing 'by'
        if value == before:
            break
    return " ".join(value.split())


def finalize(record, artists=None):
    """Clean placeholders and fill script forms, preferring known singer spellings."""
    for key in ("title_am", "title_latin", "artist_am", "artist_latin", "album"):
        if key in record:
            record[key] = clean_name(record[key])
    artists = load_artists() if artists is None else artists
    known = next((known_artist(record.get(key, ""), artists) for key in ("artist_am", "artist_latin")
                  if known_artist(record.get(key, ""), artists)), None)
    if known:
        record["artist_am"] = known.get("amharic") or record.get("artist_am", "")
        record["artist_latin"] = known.get("latin") or record.get("artist_latin", "")
        record["artist_known"] = True
    if record.get("title_am") and not record.get("title_latin"):
        record["title_latin"] = romanize(record["title_am"], title_case=True)
        record["title_latin_auto"] = True
    if record.get("artist_am") and not record.get("artist_latin"):
        record["artist_latin"] = romanize(record["artist_am"], title_case=True)
        record["artist_latin_auto"] = True
    for key in ("title_latin", "artist_latin"):
        value = record.get(key, "")
        if value:
            record[key] = " ".join(w[:1].upper() + w[1:] for w in value.split())
    return record


def learn_from_titles(record, titles):
    """Fill a missing Ge'ez title/artist from titles that show both scripts (YouTube, lyrics sites)."""
    record = finalize(record)
    want = []
    if not record.get("title_am") and record.get("title_latin"):
        want.append(("title_am", record["title_latin"]))
    if not record.get("artist_am") and record.get("artist_latin"):
        want.append(("artist_am", record["artist_latin"]))
    if not want:
        return record
    runs = []
    for title in titles:
        for part in SEPARATORS.split(title or ""):
            part = strip_junk(part)
            for run in re.findall(r"[ሀ-፿][ሀ-፿\s፡]*[ሀ-፿]", part):
                run = " ".join(run.replace("፡", " ").split())
                if len(run) >= 2:
                    runs.append(run)
    for key, latin in want:
        scored = {}
        for run in runs:
            s = similar(run, latin)
            if s >= 0.62:
                k = fold(run)
                scored.setdefault(k, [run, 0.0, 0])
                scored[k][1] = max(scored[k][1], s)
                scored[k][2] += 1
        if scored:
            run, s, count = max(scored.values(), key=lambda x: (x[1] + 0.03 * min(x[2], 5)))
            record[key] = run
            record.setdefault("learned", {})[key] = {"from": "titles", "similarity": round(s, 2), "count": count}
    return record



def learn_from_lyrics(record, candidate, protected=None):
    """Use metadata only from the lyric candidate already accepted against this recording.

    A catalogue heading/track identity is stronger than a nonempty audio tag.
    Explicit correction headers win, and the catalogue singer must agree with
    the identified singer before any title is replaced.
    """
    metadata = candidate.get("metadata")
    if not isinstance(metadata, dict) or any(
            (protected or {}).get(key) for key in ("title_am", "title_latin")):
        return record
    source = candidate.get("source", "")
    if not (source in ("library", "lrclib") or source.startswith(("web:", "site:"))):
        return record
    metadata = finalize({k: metadata.get(k, "") for k in
                         ("title_am", "title_latin", "artist_am", "artist_latin")})
    singers = [record.get(k, "") for k in ("artist_am", "artist_latin") if record.get(k)]
    catalogue_singer = " ".join(metadata.get(k, "") for k in ("artist_am", "artist_latin"))
    if not singers or not catalogue_singer or not same_person_name(catalogue_singer, *singers):
        return record
    if not (metadata.get("title_am") or metadata.get("title_latin")):
        return record

    updated = dict(record)
    previous = {k: record.get(k, "") for k in ("title_am", "title_latin")}
    for key in ("title_am", "title_latin"):
        value = metadata.get(key, "")
        other = "title_latin" if key == "title_am" else "title_am"
        if not value and record.get(key) and similar(record[key], metadata.get(other, "")) >= 0.8:
            value = record[key]
        # Keep a valid existing spelling when the script-normalized titles agree.
        if value and record.get(key) and fold(value) == fold(record[key]):
            value = record[key]
        updated[key] = value
    if metadata.get("title_latin_auto"):
        updated["title_latin_auto"] = True
    else:
        updated.pop("title_latin_auto", None)
    if all(updated.get(k, "") == value for k, value in previous.items()):
        return record
    updated["learned"] = dict(record.get("learned", {}))
    updated["learned"]["title"] = {"from": "accepted_lyrics", "source": source,
                                  "url": candidate.get("url", ""), "previous": previous}
    return updated


def slug(text):
    text = latin_key(text) or fold(text)
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "unknown"
