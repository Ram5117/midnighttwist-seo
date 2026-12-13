import os
import json
import time
import base64
import requests
from google import genai
from pydantic import BaseModel
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build


RELEVANT_KEYWORDS = (
    "seo", "youtube", "instagram", "social", "short", "reel",
    "video", "hook", "viral", "title", "caption", "hashtag",
    "copy", "content", "story", "growth"
)


class VideoSEO(BaseModel):
    yt_title: str
    yt_description: str
    yt_tags: list[str]
    ig_caption: str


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
        matched = [
            p for p in skill_files
            if any(k in p.lower() for k in custom_filter)
        ]
    elif len(skill_files) > 6:
        matched = [
            p for p in skill_files
            if any(k in p.lower() for k in RELEVANT_KEYWORDS)
        ]
    else:
        matched = skill_files

    selected_paths = matched or skill_files
    loaded_chunks = []

    for path in selected_paths[:10]:
        content_url = f"https://api.github.com/repos/{repo}/contents/{path}"
        c_res = requests.get(content_url, headers=headers, timeout=15)
        if c_res.status_code != 200:
            continue
        text = base64.b64decode(c_res.json()["content"]).decode("utf-8", errors="ignore")
        loaded_chunks.append(f"--- SKILL SOURCE: {repo}/{path} ---\n{text}")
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

    combined = "\n\n".join(all_chunks)
    return combined[:28000]


def load_processed():
    if os.path.exists("processed.json"):
        with open("processed.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return {"yt": [], "ig": []}


def save_processed(data):
    with open("processed.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def generate_seo(skill_rules: str, raw_notes: str) -> VideoSEO:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (
        "Follow the combined SEO and social media skill instructions below to generate "
        "optimized YouTube Shorts and Instagram Reels metadata for the thriller storytelling "
        "channel MidnightTwist. Keep curiosity high without spoiling plot twists.\n\n"
        f"=== EXTERNAL GITHUB SKILLS ===\n{skill_rules}\n\n"
        f"=== CURRENT VIDEO DETAILS ===\n{raw_notes}"
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": VideoSEO,
        },
    )
    return VideoSEO.model_validate_json(response.text)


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


def write_ig_captions(entries: list[str], overwrite: bool = False):
    if not entries:
        return
    file_exists = os.path.exists("ig_seo_captions.md")
    file_mode = "w" if overwrite or not file_exists else "a"
    with open("ig_seo_captions.md", file_mode, encoding="utf-8") as f:
        if file_mode == "w":
            f.write("# Ready-to-Paste Instagram Captions\n\n")
        else:
            f.write("\n")
        f.write("\n".join(entries))


def sync_youtube(skill_rules, processed, mode):
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
    )
    youtube = build("youtube", "v3", credentials=creds)

    limit = 150 if mode == "all_videos" else 10
    video_ids = get_channel_video_ids(youtube, max_videos=limit)
    ig_entries = []

    for video_id in reversed(video_ids):
        if mode == "new_only" and video_id in processed["yt"]:
            continue

        vid_res = youtube.videos().list(part="snippet", id=video_id).execute()
        if not vid_res.get("items"):
            continue

        snippet = vid_res["items"][0]["snippet"]
        raw_notes = (
            f"Title: {snippet.get('title', '')}\n"
            f"Description: {snippet.get('description', '')}"
        )
        seo = generate_seo(skill_rules, raw_notes)

        snippet["title"] = seo.yt_title[:100]
        snippet["description"] = seo.yt_description
        snippet["tags"] = seo.yt_tags

        youtube.videos().update(
            part="snippet",
            body={"id": video_id, "snippet": snippet},
        ).execute()

        if video_id not in processed["yt"]:
            processed["yt"].append(video_id)

        ig_entries.append(
            f"### {seo.yt_title} (`{video_id}`)\n```text\n{seo.ig_caption}\n```\n"
        )
        print(f"Updated YouTube SEO [{video_id}]: {seo.yt_title}")
        time.sleep(1)

    write_ig_captions(ig_entries, overwrite=True)


def sync_instagram(skill_rules, processed, mode):
    ig_id = os.environ.get("IG_ACCOUNT_ID")
    ig_token = os.environ.get("IG_ACCESS_TOKEN")
    if not ig_id or not ig_token:
        return

    limit = 50 if mode == "all_videos" else 10
    res = requests.get(
        f"https://graph.facebook.com/v21.0/{ig_id}/media",
        params={
            "fields": "id,caption,permalink",
            "limit": limit,
            "access_token": ig_token,
        },
        timeout=15,
    ).json()

    ig_entries = []
    for post in reversed(res.get("data", [])):
        media_id = post["id"]
        if mode == "new_only" and media_id in processed["ig"]:
            continue

        seo = generate_seo(skill_rules, f"Instagram Reel caption: {post.get('caption', '')}")
        if media_id not in processed["ig"]:
            processed["ig"].append(media_id)

        ig_entries.append(
            f"### Reel ({post.get('permalink', media_id)})\n```text\n{seo.ig_caption}\n```\n"
        )
        time.sleep(1)

    write_ig_captions(ig_entries, overwrite=False)


if __name__ == "__main__":
    run_mode = os.environ.get("RUN_MODE", "new_only")
    skill_rules = load_all_external_skills()
    processed = load_processed()
    sync_youtube(skill_rules, processed, run_mode)
    sync_instagram(skill_rules, processed, run_mode)
    save_processed(processed)
