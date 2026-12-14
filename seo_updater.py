import os
from pathlib import Path
from datetime import datetime
from google import genai
from google.genai import types

# Brand Identity Configuration
BRAND_PROFILE = """
Brand Name: After hour tales
Niche: Short-form thriller, horror, psychological suspense, and eerie true-style stories
Platforms: YouTube Shorts & Instagram Reels (vertical 9:16, 30-60 seconds)
Voice & Tone: Atmospheric, gripping, mysterious, fast-hooked, zero fluff, high retention
Audience: Fans of late-night horror stories, urban legends, plot twists, and true mystery
"""

SKILL_SEARCH_KEYWORDS = [
    "youtube",
    "reels",
    "hook",
    "caption",
    "copywriting",
    "title",
    "keyword",
    "seo",
]


def load_relevant_skills(base_dir: str = "external_skills", max_chars: int = 12000) -> str:
    """Scans cloned skill repos for matching SKILL.md files and concatenates core rules."""
    root = Path(base_dir)
    if not root.exists():
        return "No external skill files found; use default short-form video SEO best practices."

    collected = []
    total_len = 0

    for skill_file in sorted(root.rglob("SKILL.md")):
        path_lower = str(skill_file).lower()
        if any(kw in path_lower for kw in SKILL_SEARCH_KEYWORDS):
            try:
                content = skill_file.read_text(encoding="utf-8", errors="ignore").strip()
                snippet = f"### Skill Source: {skill_file}\n{content[:2200]}\n"
                if total_len + len(snippet) > max_chars:
                    break
                collected.append(snippet)
                total_len += len(snippet)
            except OSError:
                continue

    return "\n---\n".join(collected) if collected else "Use standard YouTube Shorts and Reels SEO rules."


def build_prompt(topic: str, script: str, platform: str, skills_context: str) -> str:
    return f"""You are an expert short-form video SEO strategist executing installed agent skills.

{BRAND_PROFILE}

REFERENCE AGENT SKILLS (SKILL.md):
{skills_context}

VIDEO INPUTS:
- Topic / Working Idea: {topic}
- Story Script / Summary: {script}
- Target Platform(s): {platform}

TASK:
Generate a complete, ready-to-paste SEO package tailored strictly for "After hour tales".
Follow all hook, curiosity-gap, keyword-placement, and formatting guidelines from the skills above.

OUTPUT FORMAT (Markdown):
1. **YouTube Shorts SEO**
   - **3 Title Options** (<= 60 characters each, curiosity-driven, searchable keywords, no clickbait lies)
   - **SEO Description** (First 2 lines hook with primary keywords + 3-4 lines story context + 5-8 relevant hashtags)
   - **Comma-Separated Tags** (15-20 high-intent horror/thriller Shorts tags)
   - **Pinned Comment Hook** (1 engaging question to drive comment velocity)

2. **Instagram Reels SEO**
   - **3 Scroll-Stopping First-Line Hooks** (for caption line 1 before "...more")
   - **Full Reels Caption** (Atmospheric micro-story + CTA to follow @After hour tales)
   - **Curated Hashtag Set** (8-12 balanced broad + niche thriller/horror hashtags)

3. **On-Screen Text / Cover Hook Suggestions**
   - 3 short 3-to-5-word thumbnail/cover text overlays.
"""


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

    topic = os.environ.get("STORY_TOPIC", "Untitled Midnight Thriller")
    script = os.environ.get("STORY_SCRIPT", "A late-night mystery with an unexpected twist.")
    platform = os.environ.get("TARGET_PLATFORM", "both")

    skills_context = load_relevant_skills()
    prompt = build_prompt(topic, script, platform, skills_context)

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.7,
        ),
    )

    seo_markdown = response.text or "No SEO content generated."
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    final_report = (
        f"# After hour tales — SEO Package\n"
        f"- **Generated:** {timestamp}\n"
        f"- **Topic:** {topic}\n"
        f"- **Platform:** {platform}\n\n"
        f"---\n\n"
        f"{seo_markdown}\n"
    )

    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "seo_bundle.md"
    output_path.write_text(final_report, encoding="utf-8")

    # Also write directly to GitHub Actions Job Summary for instant mobile copy-paste
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as sf:
            sf.write(final_report)

    print("SEO generation completed successfully -> output/seo_bundle.md")


if __name__ == "__main__":
    main()
