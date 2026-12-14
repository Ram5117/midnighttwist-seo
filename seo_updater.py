import os
import re
import json
import time
import base64
import requests
from google import genai
from google.genai import types
from pydantic import BaseModel
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

RELEVANT_KEYWORDS = (
    "seo", "youtube", "instagram", "social", "short", "reel",
    "video", "hook", "viral", "title", "caption", "hashtag",
    "copy", "content", "story", "growth"
)

MODELS_TO_TRY = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]

FALLBACK_ERRORS = (
    "429", "404", "500", "502", "503", "504",
    "resource_exhausted", "quota", "not found",
    "unavailable", "overloaded", "high demand",
    "service unavailable", "internal"
)


class QuotaExhaustedError(Exception):
    pass


class VideoSEO(BaseModel):
    yt_title: str
    yt_description: str
    yt_tags: list[str]
    ig_caption: str
    search_keywords: list[str]
    hashtags: list[str]


def extract_video_id(raw: str) -> str:
    item = raw.strip()
    if not item:
        return ""
    for sep in ("youtu.be/", "/shorts/", "v="):
        if sep in item:
            item = item.split(sep, 1)[1]
            break
    return item.split("?")[0].split("&")[0].split("/")[0].strip()


def detect_episode_number(*texts: str) -> str | None:
    combined = " ".join(t for t in texts if t)
    match = re.search(r"\b(?:part|pt|ep|episode)\s*[-_#:.]?\s*(\d+)\b", combined, re.IGNORECASE)
    return match.group(1) if match else None


def normalize_episode_wording(text: str) -> str:
    return re.sub(r"\b(?:part|pt|ep)\.?\s*[-_#:.]?\s*(\d+)\b", r"Episode \1", text, flags=re.IGNORECASE)


def clean_yt_title(title: str, ep_num: str | None) -> str:
    cleaned = re.sub(r"\s*#\w+", "", title).strip()
    pattern = re.compile(r"\(?\b(?:part|pt|ep|episode)\s*[-_#:.]?\s*(\d+)\b\)?", re.IGNORECASE)
    if ep_num:
        target = f"(Episode {ep_num})"
        cleaned = pattern.sub(target, cleaned, count=1) if pattern.search(cleaned) else f"{cleaned.rstrip()} {target}"
    else:
        cleaned = pattern.sub(lambda m: f"(Episode {m.group(1)})", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()[:100]


def format_hashtags(raw_tags: list[str], is_yt: bool = True) -> str:
    tags = []
    for t in raw_tags:
        clean = re.sub(r"[^a-zA-Z0-9_]", "", t.lstrip("#"))
        if clean and clean.lower() not in ("short", "shorts"):
            tags.append(f"#{clean}")
    for default in ("AfterHourTales", "Thriller", "HorrorStories", "AnimatedStory"):
        if not any(x.lower() == f"#{default.lower()}" for x in tags):
            tags.append(f"#{default}")
    if is_yt:
        tags.insert(0, "#Shorts")
    return " ".join(tags[:8])


def format_search_keywords(raw_keywords: list[str]) -> str:
    seen = set()
    cleaned_list = []
    for kw in raw_keywords:
        clean = re.sub(r"\s+", " ", kw.lstrip("#").strip(" ,.")).lower()
        if clean and clean not in seen:
            seen.add(clean)
            cleaned_list.append(clean)
    return ", ".join(cleaned_list[:12])


def finalize_body_text(
    text: str,
    raw_tags: list[str],
    raw_keywords: list[str] | None = None,
    is_yt: bool = True,
    prefix: str = "In this town",
) -> str:
    cleaned = normalize_episode_wording(text.strip())
    cleaned = re.sub(r"(?:\n+\s*#\w+(?:\s+#\w+)*\s*)$", "", cleaned).strip()
    if not cleaned:
        cleaned = f"{prefix}..."
    elif cleaned.lower().startswith(prefix.lower()):
        cleaned = prefix + cleaned[len(prefix):]
    else:
        if cleaned[0].isupper() and not cleaned.startswith(("I ", "I'")):
            cleaned = cleaned[0].lower() + cleaned[1:]
        cleaned = f"{prefix}, {cleaned}"

    parts = [cleaned]
    kw_block = format_search_keywords(raw_keywords or [])
    if kw_block:
        parts.append(kw_block)
    parts.append(format_hashtags(raw_tags, is_yt=is_yt))
    return "\n\n".join(parts)


def get_api_keys() -> list[str]:
    raw = f"{os.environ.get('GEMINI_API_KEYS', '')},{os.environ.get('GEMINI_API_KEY', '')}"
    keys = list(dict.fromkeys(k.strip() for k in re.split(r"[\s,]+", raw) if k.strip()))
    if not keys:
        raise RuntimeError("No Gemini API key found in GEMINI_API_KEYS or GEMINI_API_KEY.")
    print(f"Loaded {len(keys)} unique Gemini API key(s).")
    return keys


def github_headers() -> dict:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def load_all_external_skills() -> str:
    repos = [r.strip().strip("/") for r in os.environ.get("SKILL_REPOS", "").split(",") if r.strip()]
    custom_filter = [k.strip().lower() for k in os.environ.get("SKILL_FILTER", "").split(",") if k.strip()]
    headers = github_headers()
    chunks = []

    for repo in repos:
        try:
            tree = requests.get(
                f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1",
                headers=headers, timeout=15
            ).json().get("tree", [])
            blobs = [i["path"] for i in tree if i.get("type") == "blob"]
            files = [p for p in blobs if p.lower().endswith("skill.md")]
            if not files:
                skip = {"readme.md", "license.md", "contributing.md", "changelog.md"}
                files = [p for p in blobs if p.lower().endswith(".md") and os.path.basename(p).lower() not in skip]

            if custom_filter:
                selected = [p for p in files if any(k in p.lower() for k in custom_filter)] or files
            elif len(files) > 6:
                selected = [p for p in files if any(k in p.lower() for k in RELEVANT_KEYWORDS)] or files
            else:
                selected = files

            for path in selected[:6]:
                res = requests.get(f"https://api.github.com/repos/{repo}/contents/{path}", headers=headers, timeout=15)
                if res.status_code == 200:
                    text = base64.b64decode(res.json()["content"]).decode("utf-8", errors="ignore")
                    chunks.append(f"--- SKILL: {repo}/{path} ---\n{text[:2200]}")
                    print(f"Loaded skill: {repo}/{path}")
        except Exception as exc:
            print(f"Warning: could not fetch skills from {repo}: {exc}")

    if not chunks:
        raise RuntimeError("No skill files could be loaded from SKILL_REPOS.")
    return "\n\n".join(chunks)[:12000]


def fetch_video_transcript(video_id: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        langs = ["en", "en-US", "en-GB", "hi"]
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            entries = YouTubeTranscriptApi.get_transcript(video_id, languages=langs)
            return " ".join(i.get("text", "") for i in entries).strip()
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=langs)
        return " ".join(getattr(s, "text", "") for s in fetched).strip()
    except Exception as exc:
        print(f"Transcript unavailable for {video_id}: {exc}")
        return ""


def load_processed() -> dict:
    if os.path.exists("processed.json"):
        with open("processed.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            for key in ("yt", "ig", "releases"):
                data.setdefault(key, [])
            return data
    return {"yt": [], "ig": [], "releases": []}


def save_processed(data: dict):
    with open("processed.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def append_ig_caption(entry: str):
    exists = os.path.exists("ig_seo_captions.md")
    with open("ig_seo_captions.md", "a", encoding="utf-8") as f:
        if not exists:
            f.write("# Published & Ready-to-Paste Social SEO Log\n\n")
        f.write(entry + "\n")


def upload_video_to_gemini(client, path: str):
    uploaded = client.files.upload(file=path)
    for _ in range(30):
        info = client.files.get(name=uploaded.name)
        state = getattr(info.state, "name", str(info.state)).upper()
        if "ACTIVE" in state:
            return info
        if "FAILED" in state:
            raise RuntimeError(f"Gemini video processing failed: {state}")
        time.sleep(3)
    return uploaded


def generate_seo(skill_rules: str, raw_notes: str, api_keys: list[str], video_id: str | None = None, local_video_path: str | None = None, ep_num: str | None = None) -> VideoSEO:
    ep_rule = (
        f"6. MANDATORY EPISODE NUMBER: This video is Episode {ep_num}. You MUST include '(Episode {ep_num})' in yt_title and say 'Episode {ep_num}' (NEVER 'Part' or 'Ep')."
        if ep_num else
        "6. EPISODE NAMING RULE: Always write 'Episode X' (e.g. '(Episode 2)') and NEVER 'Part' or 'Ep'. Do NOT invent an episode number unless the video's audio or on-screen text explicitly states it."
    )
    prompt = (
        "Follow the SEO and social media skill rules below to generate optimized YouTube Shorts and "
        "Instagram Reels metadata for the thriller storytelling channel After Hour Tales (@AfterHourTales).\n\n"
        "CRITICAL RULES:\n"
        "1. Watch the attached video (if provided) and read the spoken transcript carefully.\n"
        "2. Base title, description, tags, and caption STRICTLY on the actual plot, dialogue, and visuals.\n"
        "3. IGNORE generic upload dates or filenames—never invent a plot from a date.\n"
        "4. Build suspense without spoiling the final twist.\n"
        "5. EVERY YouTube description and Instagram caption MUST start with 'In this town' (e.g. 'In this town, ...').\n"
        f"{ep_rule}\n"
        "7. TITLE HASHTAG RULE: NEVER put '#shorts', '#short', or ANY '#' hashtag inside yt_title.\n"
        "8. HASHTAGS RULE: Provide 5-7 relevant story/thriller hashtags in 'hashtags'.\n"
        "9. SEARCH KEYWORDS RULE: Provide 8-12 lowercase, non-hashtag search phrases in 'search_keywords' "
        "matching the video's exact plot, visuals, mood, and format (e.g., 'animated horror story, scary thriller short, "
        "midnight mystery, plot twist story, creepy town mystery, suspense reel, horror animation, scary story').\n\n"
        f"=== EXTERNAL GITHUB SKILLS ===\n{skill_rules}\n\n"
        f"=== VIDEO METADATA & TRANSCRIPT ===\n{raw_notes}"
    )

    last_error = None
    for idx, api_key in enumerate(api_keys, start=1):
        client = genai.Client(api_key=api_key)
        uploaded_file = None
        if local_video_path and os.path.exists(local_video_path):
            try:
                uploaded_file = upload_video_to_gemini(client, local_video_path)
            except Exception as exc:
                print(f"Video file upload fallback on Key #{idx}: {exc}")

        try:
            for model in MODELS_TO_TRY:
                payloads = []
                if uploaded_file:
                    payloads.append([uploaded_file, prompt])
                elif video_id:
                    payloads.append([types.Part.from_uri(file_uri=f"https://www.youtube.com/watch?v={video_id}", mime_type="video/mp4"), prompt])
                payloads.append(prompt)

                for content in payloads:
                    try:
                        res = client.models.generate_content(
                            model=model,
                            contents=content,
                            config={"response_mime_type": "application/json", "response_schema": VideoSEO},
                        )
                        seo = VideoSEO.model_validate_json(res.text)
                        seo.yt_title = clean_yt_title(seo.yt_title, ep_num)
                        seo.yt_description = finalize_body_text(
                            seo.yt_description, seo.hashtags, raw_keywords=seo.search_keywords, is_yt=True
                        )
                        seo.ig_caption = finalize_body_text(
                            seo.ig_caption, seo.hashtags, raw_keywords=seo.search_keywords, is_yt=False
                        )
                        return seo
                    except Exception as exc:
                        last_error = exc
                        err = str(exc).lower()
                        if isinstance(content, list):
                            print(f"Video input failed on Key #{idx} ({model}): {exc} -> trying text fallback...")
                            continue
                        if any(k in err for k in FALLBACK_ERRORS):
                            print(f"Skipping Key #{idx} ({model}): {exc}")
                            time.sleep(2)
                            break
                        raise
        finally:
            if uploaded_file:
                try:
                    client.files.delete(name=uploaded_file.name)
                except Exception:
                    pass

    raise QuotaExhaustedError(f"All Gemini keys and fallback models failed: {last_error}")


def get_youtube_client():
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
    )
    return build("youtube", "v3", credentials=creds)


def upload_youtube_short(youtube, path: str, seo: VideoSEO) -> str:
    media = MediaFileUpload(path, mimetype="video/mp4", chunksize=5 * 1024 * 1024, resumable=True)
    req = youtube.videos().insert(
        part="snippet,status",
        body={
            "snippet": {"title": seo.yt_title[:100], "description": seo.yt_description, "tags": seo.yt_tags, "categoryId": "24"},
            "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False},
        },
        media_body=media,
    )
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    return resp["id"]


def get_ig_base_url(token: str) -> str:
    return "https://graph.instagram.com/v21.0" if token.startswith("IG") else "https://graph.facebook.com/v21.0"


def publish_instagram_reel(ig_id: str, ig_token: str, base_url: str, video_url: str, caption: str) -> tuple[str, str]:
    create_res = requests.post(
        f"{base_url}/{ig_id}/media",
        data={"media_type": "REELS", "video_url": video_url, "caption": caption, "share_to_feed": "true", "access_token": ig_token},
        timeout=30,
    ).json()
    container_id = create_res.get("id")
    if not container_id:
        raise RuntimeError(f"Instagram container creation failed: {create_res}")

    for _ in range(20):
        time.sleep(15)
        st = requests.get(f"{base_url}/{container_id}", params={"fields": "status_code,status", "access_token": ig_token}, timeout=15).json()
        if st.get("status_code") == "FINISHED":
            break
        if st.get("status_code") in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram Reel processing failed: {st}")

    pub_res = requests.post(f"{base_url}/{ig_id}/media_publish", data={"creation_id": container_id, "access_token": ig_token}, timeout=30).json()
    media_id = pub_res.get("id")
    if not media_id:
        raise RuntimeError(f"Instagram Reel publish failed: {pub_res}")

    permalink = media_id
    try:
        time.sleep(4)
        permalink = requests.get(f"{base_url}/{media_id}", params={"fields": "permalink", "access_token": ig_token}, timeout=15).json().get("permalink", media_id)
    except Exception:
        pass
    return media_id, permalink


def delete_github_release(repo_slug: str, release_id: int, tag_name: str):
    headers = github_headers()
    try:
        requests.delete(f"https://api.github.com/repos/{repo_slug}/releases/{release_id}", headers=headers, timeout=15)
        if tag_name:
            requests.delete(f"https://api.github.com/repos/{repo_slug}/git/refs/tags/{requests.utils.quote(tag_name, safe='')}", headers=headers, timeout=15)
        print(f"Cleaned up temporary GitHub Release '{tag_name}'.")
    except Exception as exc:
        print(f"Warning: could not delete temporary release '{tag_name}': {exc}")


def process_release_event(skill_rules, processed, api_keys) -> bool:
    repo_slug = os.environ.get("GITHUB_REPOSITORY", "Ram5117/midnighttwist-seo").strip()
    release_tag = os.environ.get("RELEASE_TAG", "").strip()
    headers = github_headers()

    print(f"Checking GitHub Releases in {repo_slug} (RELEASE_TAG='{release_tag or 'ALL'}')...")
    if release_tag:
        res = requests.get(f"https://api.github.com/repos/{repo_slug}/releases/tags/{requests.utils.quote(release_tag, safe='')}", headers=headers, timeout=20)
        if res.status_code == 404:
            print(f"No release found with tag '{release_tag}'.")
            return False
        res.raise_for_status()
        releases = [res.json()]
    else:
        res = requests.get(f"https://api.github.com/repos/{repo_slug}/releases", params={"per_page": 5}, headers=headers, timeout=20)
        releases = res.json() if res.status_code == 200 else []
        print(f"Fetched {len(releases)} release(s) from GitHub API.")

    youtube = get_youtube_client()
    ig_id = os.environ.get("IG_ACCOUNT_ID", "").strip()
    ig_token = os.environ.get("IG_ACCESS_TOKEN", "").strip()
    handled = False

    for rel in reversed(releases):
        rel_id = str(rel.get("id", ""))
        tag_name = rel.get("tag_name", "")
        rel_name = rel.get("name", "")
        if not rel_id:
            continue
        if rel_id in processed["releases"]:
            print(f"Skipping release '{rel_name}' (tag: '{tag_name}', id: {rel_id}) - already in processed.json.")
            continue

        assets = [a for a in rel.get("assets", []) if a.get("name", "").lower().endswith((".mp4", ".mov"))]
        if not assets:
            print(f"Skipping release '{rel_name}' (tag: '{tag_name}') - no .mp4 or .mov assets attached.")
            continue

        rel_notes = f"{rel_name} {rel.get('body', '')}".strip()
        for asset in assets:
            name = asset["name"]
            url = asset["browser_download_url"]
            local_path = f"/tmp/{rel_id}_{name}"
            ep_num = detect_episode_number(name, tag_name, rel_notes)
            try:
                print(f"Downloading '{name}' from '{tag_name}' (Detected Episode: {ep_num or 'None'})...")
                with requests.get(url, stream=True, timeout=180) as r:
                    r.raise_for_status()
                    with open(local_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=524288):
                            if chunk:
                                f.write(chunk)

                seo = generate_seo(
                    skill_rules,
                    f"Release Notes: {rel_notes}\nFilename: {name}\nWatch the attached video carefully for the plot.",
                    api_keys,
                    local_video_path=local_path,
                    ep_num=ep_num,
                )
                yt_id = upload_youtube_short(youtube, local_path, seo)
                processed["yt"].append(yt_id)
                print(f"Published YouTube Short [https://youtube.com/shorts/{yt_id}]: {seo.yt_title}")

                ig_link = "Skipped (IG secrets missing)"
                if ig_id and ig_token:
                    ig_media_id, ig_link = publish_instagram_reel(ig_id, ig_token, get_ig_base_url(ig_token), url, seo.ig_caption)
                    processed["ig"].append(ig_media_id)
                    print(f"Published Instagram Reel [{ig_link}]")

                append_ig_caption(f"### {seo.yt_title}\n- **YouTube Short:** https://youtube.com/shorts/{yt_id}\n- **Instagram Reel:** {ig_link}\n```text\n{seo.ig_caption}\n```")
                handled = True
            finally:
                if os.path.exists(local_path):
                    os.remove(local_path)

        processed["releases"].append(rel_id)
        save_processed(processed)
        delete_github_release(repo_slug, int(rel_id), tag_name)

    return handled


def sync_youtube(skill_rules, processed, mode, api_keys):
    youtube = get_youtube_client()
    target_ids = [vid for vid in (extract_video_id(x) for x in os.environ.get("TARGET_VIDEO_IDS", "").split(",")) if vid]

    if target_ids:
        processed["yt"] = [v for v in processed["yt"] if v not in target_ids]
        save_processed(processed)
        video_ids = list(reversed(target_ids))
        batch_cap = len(target_ids)
    else:
        if mode == "all_videos":
            processed["yt"] = []
            save_processed(processed)
        limit = 150 if mode in ("all_videos", "resume_all") else 10
        batch_cap = 20 if mode in ("all_videos", "resume_all") else 5
        uploads_id = youtube.channels().list(part="contentDetails", mine=True).execute()["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
        video_ids, page = [], None
        while len(video_ids) < limit:
            pl = youtube.playlistItems().list(part="snippet", playlistId=uploads_id, maxResults=min(50, limit - len(video_ids)), pageToken=page).execute()
            video_ids.extend(i["snippet"]["resourceId"]["videoId"] for i in pl.get("items", []))
            page = pl.get("nextPageToken")
            if not page:
                break

    count = 0
    for vid in reversed(video_ids):
        if vid in processed["yt"] or count >= batch_cap:
            continue
        items = youtube.videos().list(part="snippet", id=vid).execute().get("items", [])
        if not items:
            continue

        snippet = items[0]["snippet"]
        old_title = snippet.get("title", "")
        old_desc = snippet.get("description", "")
        category_id = snippet.get("categoryId", "24")
        ep_num = detect_episode_number(old_title, old_desc)
        transcript = fetch_video_transcript(vid)

        raw_notes = (
            f"Current Title: {old_title}\n"
            f"Current Description: {old_desc}\n"
            f"Spoken Transcript: {transcript or 'Unavailable'}"
        )

        seo = generate_seo(
            skill_rules,
            raw_notes,
            api_keys,
            video_id=vid,
            ep_num=ep_num,
        )

        youtube.videos().update(
            part="snippet",
            body={
                "id": vid,
                "snippet": {
                    "title": seo.yt_title[:100],
                    "description": seo.yt_description,
                    "tags": seo.yt_tags,
                    "categoryId": category_id,
                },
            },
        ).execute()

        processed["yt"].append(vid)
        save_processed(processed)
        append_ig_caption(
            f"### {seo.yt_title}\n"
            f"- **YouTube Short:** https://youtube.com/shorts/{vid}\n"
            f"- **Instagram Reel:** Ready to paste\n"
            f"```text\n{seo.ig_caption}\n```"
        )
        print(f"Updated YouTube Short [https://youtube.com/shorts/{vid}]: {seo.yt_title}")
        count += 1
        time.sleep(2)


def main():
    api_keys = get_api_keys()
    skill_rules = load_all_external_skills()
    processed = load_processed()

    mode = os.environ.get("RUN_MODE", "new_only").strip()
    release_tag = os.environ.get("RELEASE_TAG", "").strip()
    target_ids = os.environ.get("TARGET_VIDEO_IDS", "").strip()

    handled_release = process_release_event(skill_rules, processed, api_keys)
    try:
        if not release_tag or target_ids:
            if not handled_release or target_ids or mode in ("all_videos", "resume_all"):
                sync_youtube(skill_rules, processed, mode, api_keys)
    except QuotaExhaustedError as exc:
        print(f"Stopped early due to API quota limit (progress saved): {exc}")


if __name__ == "__main__":
    main()
