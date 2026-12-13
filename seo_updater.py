import os
import json
import time
import base64
import requests
from google import genai
from google.genai import types
from pydantic import BaseModel
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build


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

FALLBACK_ERROR_KEYWORDS = (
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


def extract_video_id(raw: str) -> str:
    item = raw.strip()
    if not item:
        return ""
    if "youtu.be/" in item:
        item = item.split("youtu.be/", 1)[1]
    elif "/shorts/" in item:
        item = item.split("/shorts/", 1)[1]
    elif "v=" in item:
        item = item.split("v=", 1)[1]
    return item.split("?")[0].split("&")[0].split("/")[0].strip()


def enforce_opening_phrase(text: str, prefix: str = "In this town") -> str:
    cleaned = text.strip()
    if not cleaned:
        return f"{prefix}..."
    if cleaned.lower().startswith(prefix.lower()):
        return prefix + cleaned[len(prefix):]
    if cleaned[0].isupper() and not cleaned.startswith(("I ", "I'")):
        cleaned = cleaned[0].lower() + cleaned[1:]
    return f"{prefix}, {cleaned}"


def get_api_keys() -> list[str]:
    multi = os.environ.get("GEMINI_API_KEYS", "")
    single = os.environ.get("GEMINI_API_KEY", "")
    raw = f"{multi},{single}"
    keys = []
    for k in raw.split(","):
        cleaned = k.strip()
        if cleaned and cleaned not in keys:
            keys.append(cleaned)
    if not keys:
        raise RuntimeError("No Gemini API key found in GEMINI_API_KEYS or GEMINI_API_KEY.")
    return keys


def fetch_repo_skills(repo: str, headers: dict, custom_filter: list[str]) -> list[str]:
    tree_url = f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1"
    tree_res = requests.get(tree_url, headers=headers, timeout=15)
    tree_res.raise_for_status()

    blobs = [
        item["path"]
        for item in tree_res.json().get("tree", [])
        if item.get("type") == "blob"
    ]

    skill_files = [p for p in blobs if p.lower().endswith("skill.md")]

    if not skill_files:
        ignored = {"readme.md", "license.md", "contributing.md", "changelog.md"}
        skill_files = [
            p for p in blobs
            if p.lower().endswith(".md") and os.path.basename(p).lower() not in ignored
        ]

    if custom_filter:
        matched = [p for p in skill_files if any(k in p.lower() for k in custom_filter)]
    elif len(skill_files) > 6:
        matched = [p for p in skill_files if any(k in p.lower() for k in RELEVANT_KEYWORDS)]
    else:
        matched = skill_files

    selected_paths = matched or skill_files
    loaded_chunks = []

    for path in selected_paths[:6]:
        content_url = f"https://api.github.com/repos/{repo}/contents/{path}"
        c_res = requests.get(content_url, headers=headers, timeout=15)
        if c_res.status_code != 200:
            continue
        text = base64.b64decode(c_res.json()["content"]).decode("utf-8", errors="ignore")
        loaded_chunks.append(f"--- SKILL: {repo}/{path} ---\n{text[:2200]}")
        print(f"Loaded skill: {repo}/{path}")

    return loaded_chunks


def load_all_external_skills() -> str:
    repos = [
        r.strip().strip("/")
        for r in os.environ.get("SKILL_REPOS", "").split(",")
        if r.strip()
    ]
    custom_filter = [
        k.strip().lower()
        for k in os.environ.get("SKILL_FILTER", "").split(",")
        if k.strip()
    ]

    headers = {"Accept": "application/vnd.github+json"}
    gh_token = os.environ.get("GITHUB_TOKEN")
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    all_chunks = []
    for repo in repos:
        try:
            all_chunks.extend(fetch_repo_skills(repo, headers, custom_filter))
        except Exception as exc:
            print(f"Warning: could not fetch skills from {repo}: {exc}")

    if not all_chunks:
        raise RuntimeError("No skill files could be loaded from SKILL_REPOS.")

    return "\n\n".join(all_chunks)[:12000]


def fetch_video_transcript(video_id: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            entries = YouTubeTranscriptApi.get_transcript(
                video_id, languages=["en", "en-US", "en-GB", "hi"]
            )
            return " ".join(item.get("text", "") for item in entries).strip()
        ytt = YouTubeTranscriptApi()
        fetched = ytt.fetch(video_id, languages=["en", "en-US", "en-GB", "hi"])
        return " ".join(getattr(snippet, "text", "") for snippet in fetched).strip()
    except Exception as exc:
        print(f"Transcript unavailable for {video_id}: {exc}")
        return ""


def load_processed():
    if os.path.exists("processed.json"):
        with open("processed.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return {"yt": [], "ig": []}


def save_processed(data):
    with open("processed.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def append_ig_caption(entry: str):
    file_exists = os.path.exists("ig_seo_captions.md")
    with open("ig_seo_captions.md", "a", encoding="utf-8") as f:
        if not file_exists:
            f.write("# Ready-to-Paste Instagram Captions\n\n")
        f.write(entry + "\n")


def generate_seo(
    skill_rules: str,
    raw_notes: str,
    api_keys: list[str],
    video_id: str | None = None,
) -> VideoSEO:
    prompt = (
        "Follow the SEO and social media skill rules below to generate optimized "
        "YouTube Shorts and Instagram Reels metadata for the thriller storytelling "
        "channel After Hour Tales (@AfterHourTales).\n\n"
        "CRITICAL CONTENT RULES:\n"
        "1. Watch the attached video (if provided) and read the spoken transcript carefully.\n"
        "2. Base the YouTube title, description, tags, and Instagram caption STRICTLY on "
        "the actual plot, characters, dialogue, and visuals in the video.\n"
        "3. IGNORE generic default upload dates (like 'December 13, 2026') or camera "
        "filenames in the existing title—never invent a story based on an upload date.\n"
        "4. Build curiosity and suspense without spoiling the final twist.\n"
        "5. EVERY YouTube description and Instagram caption MUST start with the exact "
        "phrase 'In this town' (for example: 'In this town, ...') and flow naturally "
        "into the story.\n\n"
        f"=== EXTERNAL GITHUB SKILLS ===\n{skill_rules}\n\n"
        f"=== VIDEO METADATA & SPOKEN TRANSCRIPT ===\n{raw_notes}"
    )

    last_error = None
    for key_idx, api_key in enumerate(api_keys, start=1):
        client = genai.Client(api_key=api_key)
        for model_name in MODELS_TO_TRY:
            payloads = []
            if video_id:
                yt_url = f"https://www.youtube.com/watch?v={video_id}"
                payloads.append(
                    [types.Part.from_uri(file_uri=yt_url, mime_type="video/mp4"), prompt]
                )
            payloads.append(prompt)

            for content_payload in payloads:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=content_payload,
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": VideoSEO,
                        },
                    )
                    seo = VideoSEO.model_validate_json(response.text)
                    seo.yt_description = enforce_opening_phrase(seo.yt_description)
                    seo.ig_caption = enforce_opening_phrase(seo.ig_caption)
                    return seo
                except Exception as exc:
                    last_error = exc
                    err_str = str(exc).lower()
                    if isinstance(content_payload, list) and (
                        "400" in err_str
                        or "invalid_argument" in err_str
                        or "permission" in err_str
                        or "unsupported" in err_str
                    ):
                        print(f"Video URL unsupported on {model_name}, retrying with transcript...")
                        continue

                    if any(code in err_str for code in FALLBACK_ERROR_KEYWORDS):
                        print(f"Skipping Key #{key_idx} ({model_name}): {exc}")
                        time.sleep(4)
                        break
                    raise

    raise QuotaExhaustedError(f"All Gemini keys and fallback models hit limits: {last_error}")


def get_channel_video_ids(youtube, max_videos=150):
    ch_res = youtube.channels().list(part="contentDetails", mine=True).execute()
    uploads_id = ch_res["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]

    video_ids = []
    next_page_token = None

    while len(video_ids) < max_videos:
        pl_res = youtube.playlistItems().list(
            part="snippet",
            playlistId=uploads_id,
            maxResults=min(50, max_videos - len(video_ids)),
            pageToken=next_page_token,
        ).execute()

        for item in pl_res.get("items", []):
            video_ids.append(item["snippet"]["resourceId"]["videoId"])

        next_page_token = pl_res.get("nextPageToken")
        if not next_page_token:
            break

    return video_ids


def sync_youtube(skill_rules, processed, mode, api_keys):
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
    )
    youtube = build("youtube", "v3", credentials=creds)

    target_raw = os.environ.get("TARGET_VIDEO_IDS", "")
    target_ids = [
        vid for vid in (extract_video_id(x) for x in target_raw.split(",")) if vid
    ]

    if target_ids:
        processed["yt"] = [v for v in processed["yt"] if v not in target_ids]
        save_processed(processed)
        video_ids = list(reversed(target_ids))
        batch_cap = len(target_ids)
        print(f"Force-regenerating {len(target_ids)} specific video(s): {', '.join(target_ids)}")
    else:
        if mode == "all_videos":
            processed["yt"] = []
            save_processed(processed)

        fetch_limit = 150 if mode in ("all_videos", "resume_all") else 10
        batch_cap = 20 if mode in ("all_videos", "resume_all") else 5
        video_ids = get_channel_video_ids(youtube, max_videos=fetch_limit)

    updated_count = 0

    for video_id in reversed(video_ids):
        if video_id in processed["yt"]:
            continue
        if updated_count >= batch_cap:
            print(f"Reached batch cap ({batch_cap} videos). Run 'resume_all' next to continue.")
            break

        vid_res = youtube.videos().list(part="snippet", id=video_id).execute()
        if not vid_res.get("items"):
            print(f"Video ID not found on YouTube: {video_id}")
            continue

        snippet = vid_res["items"][0]["snippet"]
        transcript = fetch_video_transcript(video_id)
        raw_notes = (
            f"Existing Title: {snippet.get('title', '')}\n"
            f"Existing Description: {snippet.get('description', '')}\n"
            f"Spoken Video Transcript: {transcript or 'Not available; rely on the attached video.'}"
        )

        seo = generate_seo(skill_rules, raw_notes, api_keys, video_id=video_id)

        snippet["title"] = seo.yt_title[:100]
        snippet["description"] = seo.yt_description
        snippet["tags"] = seo.yt_tags

        youtube.videos().update(
            part="snippet",
            body={"id": video_id, "snippet": snippet},
        ).execute()

        processed["yt"].append(video_id)
        save_processed(processed)
        append_ig_caption(f"### {seo.yt_title} (`{video_id}`)\n```text\n{seo.ig_caption}\n```")

        updated_count += 1
        print(f"[{updated_count}] Updated YouTube SEO [{video_id}]: {seo.yt_title}")
        time.sleep(12)


def sync_instagram(skill_rules, processed, mode, api_keys):
    ig_id = os.environ.get("IG_ACCOUNT_ID")
    ig_token = os.environ.get("IG_ACCESS_TOKEN")
    if not ig_id or not ig_token:
        return

    if mode == "all_videos":
        processed["ig"] = []
        save_processed(processed)

    fetch_limit = 50 if mode in ("all_videos", "resume_all") else 10
    batch_cap = 15 if mode in ("all_videos", "resume_all") else 5

    res = requests.get(
        f"https://graph.facebook.com/v21.0/{ig_id}/media",
        params={
            "fields": "id,caption,permalink",
            "limit": fetch_limit,
            "access_token": ig_token,
        },
        timeout=15,
    ).json()

    updated_count = 0
    for post in reversed(res.get("data", [])):
        media_id = post["id"]
        if media_id in processed["ig"]:
            continue
        if updated_count >= batch_cap:
            break

        seo = generate_seo(
            skill_rules,
            f"Instagram Reel caption: {post.get('caption', '')}",
            api_keys,
        )
        processed["ig"].append(media_id)
        save_processed(processed)
        append_ig_caption(
            f"### Reel ({post.get('permalink', media_id)})\n```text\n{seo.ig_caption}\n```"
        )

        updated_count += 1
        print(f"[{updated_count}] Generated Instagram SEO [{media_id}]")
        time.sleep(12)


if __name__ == "__main__":
    run_mode = os.environ.get("RUN_MODE", "new_only")
    api_keys = get_api_keys()
    skill_rules = load_all_external_skills()
    processed = load_processed()

    try:
        sync_youtube(skill_rules, processed, run_mode, api_keys)
        sync_instagram(skill_rules, processed, run_mode, api_keys)
    except QuotaExhaustedError as exc:
        print(f"Paused safely due to Gemini quota limit: {exc}")
