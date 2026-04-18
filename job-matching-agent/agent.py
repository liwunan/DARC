import json
import sys
import time
from dataclasses import dataclass, field

import anthropic
import requests
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

MODEL = "claude-sonnet-4-6"
REMOTIVE_BASE_URL = "https://remotive.com/api/remote-jobs"
MAX_TOOL_ITERATIONS = 6
MAX_JOBS_PER_SEARCH = 10
RESUME_SENTINEL = "---"

console = Console()


@dataclass
class UserProfile:
    raw_resume: str
    skills: list[str] = field(default_factory=list)
    job_titles: list[str] = field(default_factory=list)
    years_experience: int | None = None
    preferred_roles: list[str] = field(default_factory=list)
    location_preference: str = "remote"
    summary: str = ""


@dataclass
class JobListing:
    id: int
    title: str
    company: str
    url: str
    location: str
    job_type: str
    salary: str
    tags: list[str]
    description_snippet: str
    relevance_explanation: str = ""
    rank: int = 99


SEARCH_JOBS_TOOL = {
    "name": "search_jobs",
    "description": (
        "Search for remote job listings on Remotive.com. "
        "Call this multiple times with different queries to find diverse matches. "
        "Returns a list of job postings with title, company, location, salary, tags, and description."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search keywords, e.g. 'python backend engineer' or 'machine learning remote'. Keep concise (2-5 words).",
            },
            "category": {
                "type": "string",
                "description": "Optional Remotive category filter. Omit if unsure.",
                "enum": [
                    "software-dev",
                    "devops-sysadmin",
                    "design",
                    "marketing",
                    "writing",
                    "product",
                    "finance",
                    "data",
                    "hr",
                    "qa",
                ],
            },
        },
        "required": ["query"],
    },
}

RESUME_PARSE_SYSTEM = """You are a career profile extractor. Given a resume or bio text, extract a structured JSON profile with these exact fields:
{
  "skills": ["list", "of", "technical", "and", "soft", "skills"],
  "job_titles": ["past", "and", "target", "job", "titles"],
  "years_experience": <integer or null>,
  "preferred_roles": ["role type preferences"],
  "location_preference": "<string: remote/hybrid/onsite/country preference>",
  "summary": "<one paragraph synthesis of the candidate>"
}
Return ONLY valid JSON, no markdown fences."""

JOB_SEARCH_SYSTEM = """You are a job-matching specialist. You will receive a candidate's structured profile. Your task:
1. Search for 3-5 different job queries using the search_jobs tool, varying keywords to maximize coverage (different skill angles, seniority levels, role variations).
2. After searching, analyze ALL jobs found across all searches.
3. Return a JSON array of the top 5-8 most relevant jobs ranked by fit, each with:
   {"id": <job id>, "rank": <1-8, 1=best>, "relevance_explanation": "<2-3 sentences explaining why this job fits the profile>"}
Return ONLY the JSON array after you have finished all searches. No markdown fences."""


def get_resume_from_user() -> str:
    console.print(f"\n[bold]Paste your resume or bio below.[/bold]")
    console.print(
        f"[dim]When done, type [bold]{RESUME_SENTINEL}[/bold] on its own line and press Enter.[/dim]\n"
    )
    lines = []
    try:
        while True:
            line = input()
            if line.strip() == RESUME_SENTINEL:
                break
            lines.append(line)
    except EOFError:
        pass
    return "\n".join(lines)


def _safe_json_loads(text: str) -> dict | list:
    text = text.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[-1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    return json.loads(text.strip())


def parse_resume_with_claude(client: anthropic.Anthropic, resume_text: str) -> UserProfile:
    for attempt in range(2):
        extra_instruction = "" if attempt == 0 else "\n\nReturn ONLY raw JSON, absolutely no markdown or extra text."
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=1024,
            betas=["prompt-caching-2024-07-31"],
            system=[
                {
                    "type": "text",
                    "text": RESUME_PARSE_SYSTEM,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": resume_text,
                            "cache_control": {"type": "ephemeral"},
                        },
                        {
                            "type": "text",
                            "text": f"Extract the structured profile as JSON.{extra_instruction}",
                        },
                    ],
                }
            ],
        )
        try:
            data = _safe_json_loads(response.content[0].text)
            return UserProfile(
                raw_resume=resume_text,
                skills=data.get("skills", []),
                job_titles=data.get("job_titles", []),
                years_experience=data.get("years_experience"),
                preferred_roles=data.get("preferred_roles", []),
                location_preference=data.get("location_preference", "remote"),
                summary=data.get("summary", ""),
            )
        except (json.JSONDecodeError, KeyError):
            if attempt == 1:
                console.print("[yellow]Warning: could not fully parse profile, using partial data.[/yellow]")
                return UserProfile(raw_resume=resume_text, summary="Could not extract structured profile.")
    return UserProfile(raw_resume=resume_text)


def search_jobs(query: str, category: str | None = None) -> dict:
    params: dict = {"search": query, "limit": MAX_JOBS_PER_SEARCH}
    if category:
        params["category"] = category
    try:
        resp = requests.get(REMOTIVE_BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        jobs = []
        for j in data.get("jobs", []):
            raw_desc = j.get("description", "")
            # Strip basic HTML tags for cleaner context
            import re
            clean_desc = re.sub(r"<[^>]+>", " ", raw_desc)
            clean_desc = re.sub(r"\s+", " ", clean_desc).strip()[:800]
            jobs.append(
                {
                    "id": j.get("id"),
                    "title": j.get("title"),
                    "company_name": j.get("company_name"),
                    "url": j.get("url"),
                    "candidate_required_location": j.get("candidate_required_location", ""),
                    "job_type": j.get("job_type", ""),
                    "salary": j.get("salary", ""),
                    "tags": j.get("tags", []),
                    "description": clean_desc,
                }
            )
        return {"jobs": jobs, "job-count": len(jobs)}
    except requests.RequestException as e:
        return {"jobs": [], "job-count": 0, "error": str(e)}


def dispatch_tool_call(tool_name: str, tool_input: dict) -> str:
    if tool_name == "search_jobs":
        result = search_jobs(
            query=tool_input.get("query", ""),
            category=tool_input.get("category"),
        )
        time.sleep(0.3)  # gentle rate limiting
        return json.dumps(result)
    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def run_job_search_agent(client: anthropic.Anthropic, profile: UserProfile) -> list[JobListing]:
    profile_content = (
        f"Candidate Profile:\n"
        f"Skills: {', '.join(profile.skills)}\n"
        f"Target Job Titles: {', '.join(profile.job_titles)}\n"
        f"Years of Experience: {profile.years_experience}\n"
        f"Preferred Roles: {', '.join(profile.preferred_roles)}\n"
        f"Location Preference: {profile.location_preference}\n"
        f"Summary: {profile.summary}\n\n"
        f"Search for matching remote jobs now."
    )

    messages: list[dict] = [{"role": "user", "content": profile_content}]
    all_found_jobs: dict[int, dict] = {}
    response = None

    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=JOB_SEARCH_SYSTEM,
            tools=[SEARCH_JOBS_TOOL],
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    raw_result = dispatch_tool_call(block.name, block.input)
                    parsed = json.loads(raw_result)
                    for job in parsed.get("jobs", []):
                        if job.get("id"):
                            all_found_jobs[job["id"]] = job
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": raw_result,
                        }
                    )
            messages.append({"role": "user", "content": tool_results})

    # Extract Claude's final ranking from the last end_turn response
    rankings: list[dict] = []
    if response:
        final_text = next(
            (b.text for b in response.content if hasattr(b, "text")), "[]"
        )
        try:
            rankings = _safe_json_loads(final_text)
            if not isinstance(rankings, list):
                rankings = []
        except (json.JSONDecodeError, ValueError):
            rankings = []

    # If no valid ranking, fall back to top accumulated jobs
    if not rankings and all_found_jobs:
        rankings = [
            {"id": jid, "rank": i + 1, "relevance_explanation": ""}
            for i, jid in enumerate(list(all_found_jobs.keys())[:8])
        ]

    result = []
    for rank_info in rankings:
        job_id = rank_info.get("id")
        raw = all_found_jobs.get(job_id, {})
        if not raw:
            continue
        result.append(
            JobListing(
                id=job_id,
                title=raw.get("title", "Unknown"),
                company=raw.get("company_name", "Unknown"),
                url=raw.get("url", ""),
                location=raw.get("candidate_required_location", "Remote"),
                job_type=raw.get("job_type", ""),
                salary=raw.get("salary", "Not listed"),
                tags=raw.get("tags", []),
                description_snippet=raw.get("description", ""),
                relevance_explanation=rank_info.get("relevance_explanation", ""),
                rank=rank_info.get("rank", 99),
            )
        )
    result.sort(key=lambda j: j.rank)
    return result


def display_profile(profile: UserProfile) -> None:
    table = Table(title="Extracted Candidate Profile", box=box.ROUNDED, show_lines=True)
    table.add_column("Field", style="cyan bold", width=22)
    table.add_column("Value", style="white")
    table.add_row("Skills", ", ".join(profile.skills) or "—")
    table.add_row("Target Titles", ", ".join(profile.job_titles) or "—")
    table.add_row(
        "Years Experience",
        str(profile.years_experience) if profile.years_experience is not None else "Not specified",
    )
    table.add_row("Preferred Roles", ", ".join(profile.preferred_roles) or "—")
    table.add_row("Location Preference", profile.location_preference or "—")
    table.add_row("Summary", profile.summary or "—")
    console.print(table)


def display_results(jobs: list[JobListing]) -> None:
    if not jobs:
        console.print("[yellow]No matching jobs found. Try broadening your profile.[/yellow]")
        return

    console.print(f"\n[bold green]Found {len(jobs)} matching jobs[/bold green]\n")

    rank_styles = {
        1: ("[gold1]#1 Best Match[/gold1]", "bright_yellow"),
        2: ("[bright_white]#2 Great Match[/bright_white]", "bright_white"),
        3: ("[orange3]#3 Good Match[/orange3]", "orange3"),
    }

    for job in jobs:
        rank_label, border = rank_styles.get(job.rank, (f"[white]#{job.rank}[/white]", "blue"))

        content = Text()
        content.append(f"{job.title}\n", style="bold white")
        content.append(f"Company: {job.company}\n", style="cyan")

        meta_parts = []
        if job.location:
            meta_parts.append(job.location)
        if job.job_type:
            meta_parts.append(job.job_type)
        if job.salary:
            meta_parts.append(job.salary)
        if meta_parts:
            content.append("  |  ".join(meta_parts) + "\n", style="dim")

        if job.tags:
            content.append(f"Tags: {', '.join(job.tags[:8])}\n", style="yellow")

        if job.relevance_explanation:
            content.append(f"\nWhy it fits: {job.relevance_explanation}\n", style="italic green")

        if job.url:
            content.append(f"\nApply: {job.url}", style="underline blue")

        console.print(Panel(content, title=rank_label, border_style=border, padding=(0, 1)))
        console.print()


def main() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Job-Matching AI Agent[/bold cyan]\n[dim]Powered by Claude + Remotive API[/dim]",
            border_style="cyan",
        )
    )

    resume_text = get_resume_from_user()

    if not resume_text.strip():
        console.print("[red]No resume text provided. Exiting.[/red]")
        sys.exit(1)

    try:
        client = anthropic.Anthropic()
    except Exception as e:
        console.print(f"[red]Failed to initialize Anthropic client: {e}[/red]")
        console.print("[dim]Make sure ANTHROPIC_API_KEY is set in your environment.[/dim]")
        sys.exit(1)

    with console.status("[cyan]Step 1/3: Parsing your resume with Claude...[/cyan]"):
        profile = parse_resume_with_claude(client, resume_text)

    console.print("\n[bold green]Profile extracted:[/bold green]")
    display_profile(profile)

    console.print("\n[bold cyan]Step 2/3: Searching for matching jobs...[/bold cyan]")
    console.print("[dim](Claude will run multiple searches — this may take 20–40 seconds)[/dim]\n")

    try:
        with console.status("[cyan]Searching Remotive + ranking results...[/cyan]"):
            jobs = run_job_search_agent(client, profile)
    except anthropic.APIError as e:
        console.print(f"[red]Claude API error during job search: {e}[/red]")
        sys.exit(1)

    console.print("[bold green]Step 3/3: Results[/bold green]")
    display_results(jobs)


if __name__ == "__main__":
    main()
