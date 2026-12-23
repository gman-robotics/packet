# Intentional divergences (GMA-764)

One short file per intentional divergence: behavior in this repo that looks
wrong but is deliberate. Recording each one here stops agents from reverting
it and keeps parallel PRs from colliding on a shared list.

## Naming rule

- File name: `<NNN>-<short-kebab-slug>.md` — a 3-digit zero-padded number plus
  a lowercase ASCII kebab-case slug.
- Files must match the regex `^[0-9]{3}-[a-z0-9]+(-[a-z0-9]+)*\.md$`.
- Pick the next unused number; every prefix is unique.
- Keep each file under 50 lines.

## Required fields

Each `docs/deviations/<NNN>-<slug>.md` file contains:

- Title: `# DEV-NNN: <short title>` where `NNN` matches the filename prefix.
- `Status:` `active` or `retired`
- `Owner:` `tom` or `morgan`
- `Date:` `YYYY-MM-DD`
- `Scope:` repo-relative paths affected; every cited repo path must exist.
- Headings: `## Intentional behavior`, `## Why`, `## Do not revert`,
  `## Revisit when`.

## No shared index

Do not keep a manual list of deviation files here or anywhere else. Agents
discover active deviations by listing `docs/deviations/[0-9]*.md`. Parallel
PRs each add their own numbered file and never edit a shared list.

## Zero-PII rule

Deviation files contain zero personal data and zero live secrets: no real
names from source documents, street addresses, coordinates, house numbers,
phone numbers, emails, account numbers, API keys, OAuth codes, cron job ids,
or raw log excerpts. Use synthetic fixture ids (`text-layer`, `multi-doc`,
`shared-header`, `scan`) when a document must be named. Placeholder emails
use only the `example.test` or `example.com` domains. No database URLs or
credentials. `tests/test_deviations_registry.py` enforces this guard, the
naming rule, and the required fields on every file in this directory.

## Agent check before reverting

Before "fixing" or reverting behavior that looks wrong, list
`docs/deviations/[0-9]*.md` and read any file whose `Scope:` matches the area
you are touching. If an active deviation covers that behavior, leave it as
is; update its `Status:` to `retired` only when the owners agree to end it.
