# cv-radar

Drop a hiring ad image into `ad/` and PDF CVs into `CVs/`. A LangChain agent reads the ad,
scores every CV against it using free OpenRouter models, and writes a shortlist CSV of the
strong matches. It works for any job, and limits the shortlist to people near the job, or near a
place you choose.

## Setup

You need Python 3.11 or newer and at least one [OpenRouter API key](https://openrouter.ai/settings/keys).
Download this project, then open a terminal in its folder.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
Copy-Item .env.example .env
```

**macOS or Linux**

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -e .
cp .env.example .env
```

Open `.env` and fill it in:

```
OPENROUTER_API_KEY_1=sk-or-v1-...
OPENROUTER_API_KEY_2=
OPENROUTER_API_KEY_3=
CV_RADAR_LOCATION=
```

One key is enough; the others are backups. Leave `CV_RADAR_LOCATION` blank to use the
location in the ad, or set it yourself:

| `CV_RADAR_LOCATION` | Who can be shortlisted |
| --- | --- |
| blank | People in or near the ad's location; anywhere if the ad gives none or is fully remote |
| `Berlin` or `Leeds or York` | People in or near those places, whatever the ad says |
| `anywhere` | People from anywhere |

## Run

This one command runs the whole process. Use it every time, from the project folder.

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\cv-radar --verbose
```

**macOS or Linux**

```bash
./.venv/bin/cv-radar --verbose
```

1. Put the hiring ad image in `ad/` (`.jpg`, `.jpeg`, `.png`, `.webp` or `.bmp`).
2. Put the PDF CVs in `CVs/`. Subfolders are included.
3. Close `outputs/perfect_candidates.csv` if it is open in Excel, or saving may fail.
4. Run the command above.
5. Open `outputs/perfect_candidates.csv` for the shortlist.

If it stops early, for example at a daily limit, run the same command later to continue.
For a new job, copy the old shortlist first if you need it, since it is overwritten, and
remove any CVs that are not for the new job.

If PowerShell says `The module '.venv' could not be loaded`, it is in the wrong folder. Use
`cd "path\to\cv-radar"` to go to the project folder, then try again.

### Options

Add any of these to the command, for example `--location "Berlin"`:

| Option | Default | Purpose |
| --- | --- | --- |
| `--location` | `CV_RADAR_LOCATION`, else the ad | Shortlist only people in or near this place, or `anywhere` |
| `--cv-dir` | `CVs` | Folder of PDF CVs, including subfolders |
| `--ad-dir` | `ad` | Folder holding the ad; the newest image is used |
| `--ad-image` | | Use this exact image instead |
| `--model` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Main model, text only |
| `--fallback-models` | `nvidia/nemotron-3.5-super-vl:free,openrouter/free` | Tried in order when the main model is unavailable. Include a vision model to read the ad |
| `--batch-size` | `10` | CVs per agent run, 1 to 15 |
| `--output-json` | `outputs/screening_all_evaluations.json` | All evaluations, and the checkpoint |
| `--output-csv` | `outputs/perfect_candidates.csv` | Shortlist |
| `--api-keys` | | Comma-separated keys. Prefer `.env`: arguments stay in shell history |

Free models come and go. If one is withdrawn, pick another that supports tools from the
[free model list](https://openrouter.ai/models?max_price=0).

Exit codes: `0` done, `1` setup problem, `2` some CVs not evaluated yet (run again to resume).

## Who reaches the shortlist

A CV is shortlisted only if all of these hold. The model supplies the ratings, and the code
applies the rules:

- its tier is `Perfect Match` or `Strong Match`
- its score is at least 75
- its stated current location is in or near the target location, if there is one

Rows are sorted by score, with one row per person (matched on email or phone).

Requirements such as minimum years of experience affect the score but are not hard limits, so
check them yourself. Gender is not inferred or used, and the agent is told to ignore protected
characteristics even if the ad mentions them. Scores come from a language model and can be
wrong, so have a person review the evaluations, including rejections, before making hiring
decisions.

CVs with no readable text, such as scans, are listed for manual review instead of being scored.

## How key failover works

| Failure | Reaction |
| --- | --- |
| `429` rate limit | Key cools down until the reset time given, or 60 seconds; next key is used |
| Daily limit, `401`, `402`, `403` key or budget limit | Key is dropped for the session |
| `5xx`, network error, busy provider | Key cools down briefly for that model only |
| Model missing or unable to handle the request | Next fallback model is used |

If every key is cooling down, cv-radar waits and retries a few times, then saves and stops.

**Do not count on extra keys for extra quota.** OpenRouter
[states](https://openrouter.ai/docs/api/reference/limits) that additional accounts or API keys
do not affect rate limits. If you reach the free limit, resume later or add credit.

## Re-runs

Finished CVs are skipped, even if renamed. Edited CVs are scored again. If the ad image or
target location changes, the old results are kept in a separate file and every CV is scored
again. To rescore everything yourself, delete the checkpoint JSON.

## Privacy

CV text, including contact details, is sent to OpenRouter and the model provider it picks.
Free providers may log or train on prompts, so check your
[privacy settings](https://openrouter.ai/settings/privacy) and make sure you may share the
CVs.

Git ignores `.env` and everything you put in `ad/`, `CVs/` and `outputs/`, so keys and
candidates' data stay off GitHub. This only works if you upload with Git; dragging the folder
into the GitHub website ignores these rules.

## Tests

```
python -m pip install -e ".[dev]"
python -m pytest
```

Run these with the virtual environment's Python. Tests run offline and need no API keys.

## License

[MIT](LICENSE)
