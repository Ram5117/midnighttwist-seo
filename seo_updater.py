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


def github_headers() -> dict:
    headers = {"Accept": "application/vnd.github+json"}
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"
    return headers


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

    headers = github_headers()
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
            data = json.load(f)
            data.setdefault("yt", [])
            data.setdefault("ig", [])
            data.setdefault("releases", [])
            return data
    return {"yt": [], "ig": [], "releases": []}


def save_processed(data):
    with open("processed.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def append_ig_caption(entry: str):
    file_exists = os.path.exists("ig_seo_captions.md")
    with open("ig_seo_captions.md", "a", encoding="utf-8") as f:
        if not file_exists:
            f.write("# Published & Ready-to-Paste Social SEO Log\n\n")
        f.write(entry + "\n")


def upload_video_to_gemini(client, local_video_path: str):
    uploaded = client.files.upload(file=local_video_path)
    for _ in range(30):
        info = client.files.get(name=uploaded.name)
        state_name = getattr(info.state, "name", str(info.state)).upper()
        if "ACTIVE" in state_name:
            return info
        if "FAILED" in state_name:
            raise RuntimeError(f"Gemini video processing failed: {state_name}")
        time.sleep(3)
    return uploaded


def generate_seo(
    skill_rules: str,
    raw_notes: str,
    api_keys: list[str],
    video_id: str | None = None,
    local_video_path: str | None = None,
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
        uploaded_file = None

        if local_video_path and os.path.exists(local_video_path):
            try:
                uploaded_file = upload_video_to_gemini(client, local_video_path)
            except Exception as exc:
                print(f"Video file upload fallback on Key #{key_idx}: {exc}")

        try:
            for model_name in MODELS_TO_TRY:
                payloads = []
                if uploaded_file:
                    payloads.append([uploaded_file, prompt])
                elif video_id:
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
                        if (
                            "#shorts" not in seo.yt_title.lower()
                            and "#shorts" not in seo.yt_description.lower()
                        ):
                            seo.yt_description = f"{seo.yt_description.rstrip()}\n\n#Shorts"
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
                            print(f"Video input unsupported on {model_name}, retrying with text notes...")
                            continue

                        if any(code in err_str for code in FALLBACK_ERROR_KEYWORDS):
                            print(f"Skipping Key #{key_idx} ({model_name}): {exc}")
                            time.sleep(4)
                            break
                        raise
        finally:
            if uploaded_file:
                try:
                    client.files.delete(name=uploaded_file.name)
                except Exception:
                    pass

    raise QuotaExhaustedError(f"All Gemini keys and fallback models hit limits: {last_error}")


def get_youtube_client():
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
    )
    return build("youtube", "v3", credentials=creds)


def upload_youtube_short(youtube, local_video_path: str, seo: VideoSEO) -> str:
    media = MediaFileUpload(
        local_video_path,
        mimetype="video/mp4",
        chunksize=5 * 1024 * 1024,
        resumable=True,
    )
    request = youtube.videos().insert(
        part="snippet,status",
        body={
            "snippet": {
                "title": seo.yt_title[:100],
                "description": seo.yt_description,
                "tags": seo.yt_tags,
                "categoryId": "24",
            },
            "status": {
                "privacyStatus": "public",
                "selfDeclaredMadeForKids": False,
            },
        },
        media_body=media,
    )
    response = None
    while response is None:
        _, response = request.next_chunk()
    return response["id"]


def get_ig_base_url(token: str) -> str:
    return (
        "https://graph.instagram.com/v21.0"
        if token.startswith("IG")
        else "https://graph.facebook.com/v21.0"
    )


def publish_instagram_reel(
    ig_id: str,
    ig_token: str,
    base_url: str,
    video_url: str,
    caption: str,
) -> tuple[str, str]:
    create_res = requests.post(
        f"{base_url}/{ig_id}/media",
        data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption,
            "share_to_feed": "true",
            "access_token": ig_token,
        },
        timeout=30,
    ).json()

    container_id = create_res.get("id")
    if not container_id:
        raise RuntimeError(f"Instagram container creation failed: {create_res}")

    for _ in range(20):
        time.sleep(15)
        status_res = requests.get(
            f"{base_url}/{container_id}",
            params={"fields": "status_code,status", "access_token": ig_token},
            timeout=15,
        ).json()
        status = status_res.get("status_code")
        if status == "FINISHED":
            break
        if status in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram Reel processing failed: {status_res}")

    pub_res = requests.post(
        f"{base_url}/{ig_id}/media_publish",
        data={"creation_id": container_id, "access_token": ig_token},
        timeout=30,
    ).json()

    media_id = pub_res.get("id")
    if not media_id:
        raise RuntimeError(f"Instagram Reel publish failed: {pub_res}")

    permalink = media_id
    try:
        time.sleep(4)
        info_res = requests.get(
            f"{base_url}/{media_id}",
            params={"fields": "permalink", "access_token": ig_token},
            timeout=15,
        ).json()
        permalink = info_res.get("permalink", media_id)
    except Exception:
        pass

    return media_id, permalink


def download_asset(download_url: str, dest_path: str):
    with requests.get(download_url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if chunk:
                    f.write(chunk)


def delete_github_release(repo_slug: str, release_id: int, tag_name: str):
    headers = github_headers()
    try:
        requests.delete(
            f"https://api.github.com/repos/{repo_slug}/releases/{release_id}",
            headers=headers,
            timeout=15,
        )
        if tag_name:
            encoded_tag = requests.utils.quote(tag_name, safe="")
            requests.delete(
                f"https://api.github.com/repos/{repo_slug}/git/refs/tags/{encoded_tag}",
                headers=headers,
                timeout=15,
            )
        print(f"Cleaned up temporary GitHub Release '{tag_name}'.")
    except Exception as exc:
        print(f"Warning: could not delete temporary release '{tag_name}': {exc}")


def process_release_event(skill_rules, processed, api_keys) -> bool:
    repo_slug = os.environ.get("GITHUB_REPOSITORY", "Ram5117/midnighttwist-seo").strip()
    release_tag = os.environ.get("RELEASE_TAG", "").strip()
    headers = github_headers()

    releases_to_check = []
    if release_tag:
        encoded_tag = requests.utils.quote(release_tag, safe="")
        res = requests.get(
            f"https://api.github.com/repos/{repo_slug}/releases/tags/{encoded_tag}",
            headers=headers,
            timeout=20,
        )
        res.raise_for_status()
        releases_to_check.append(res.json())
    else:
        res = requests.get(
            f"https://api.github.com/repos/{repo_slug}/releases",
            params={"per_page": 5},
            headers=headers,
            timeout=20,
        )
        if res.status_code == 200:
            releases_to_check.extend(res.json())

    youtube = get_youtube_client()
    ig_id = os.environ.get("IG_ACCOUNT_ID", "").strip()
    ig_token = os.environ.get("IG_ACCESS_TOKEN", "").strip()
    handled_any = False

    for rel in reversed(releases_to_check):
        rel_id = str(rel.get("id", ""))
        tag_name = rel.get("tag_name", "")
        if not rel_id or rel_id in processed["releases"]:
            continue

        video_assets = [
            a for a in rel.get("assets", [])
            if a.get("name", "").lower().endswith((".mp4", ".mov"))
        ]
        if not video_assets:
            continue

        rel_notes = rel.get("body", "") or rel.get("name", "")
        all_assets_published = True

        for asset in video_assets:
            asset_name = asset["name"]
            download_url = asset["browser_download_url"]
            local_path = f"/tmp/{rel_id}_{asset_name}"

            try:
                print(f"Downloading release asset '{asset_name}' from tag '{tag_name}'...")
                download_asset(download_url, local_path)

                raw_notes = (
                    f"Release Title/Notes: {rel_notes}\n"
                    f"Video Filename: {asset_name}\n"
                    "Instruction: Watch the attached video carefully to extract the exact thriller plot."
                )
                seo = generate_seo(
                    skill_rules,
                    raw_notes,
                    api_keys,
                    local_video_path=local_path,
                )

                yt_video_id = upload_youtube_short(youtube, local_path, seo)
                processed["yt"].append(yt_video_id)
                print(f"Published YouTube Short [https://youtube.com/shorts/{yt_video_id}]: {seo.yt_title}")

                ig_permalink = "Skipped (IG secrets missing)"
                if ig_id and ig_token:
                    base_url = get_ig_base_url(ig_token)
                    ig_media_id, ig_permalink = publish_instagram_reel(
                        ig_id, ig_token, base_url, download_url, seo.ig_caption
                    )
                    processed["ig"].append(ig_media_id)
                    print(f"Published Instagram Reel [{ig_permalink}]")

                append_ig_caption(
                    f"### {seo.yt_title}\n"
                    f"- **YouTube Short:** https://youtube.com/shorts/{yt_video_id}\n"
                    f"- **Instagram Reel:** {ig_permalink}\n"
                    f"```text\n{seo.ig_caption}\n```"
                )
                handled_any = True
            except Exception:
                all_assets_published = False
                raise
            finally:
                if os.path.exists(local_path):
                    os.remove(local_path)

        if all_assets_published:
            processed["releases"].append(rel_id)
            save_processed(processed)
            delete_github_release(repo_slug, int(rel_id), tag_name)

    return handled_any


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


def sync_youtube(skill_rules, p
