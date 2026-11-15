# Synergy '26 Poker Bot — Final Verified Submission

This repository is the final submission for the IIITB Synergy '26 Pokerbots
tournament from **Team Luigi and Mario**.

## Organizer submission instructions

**Please use the complete ZIP from the GitHub release, not `bot.py` by itself.**

The bot has four required runtime files, and all four must remain together at the
root of the extracted submission directory:

- `bot.py` — entrypoint
- `accepted_a.py` — required strategy/equity module imported by the entrypoint
- `parameters.json` — required runtime parameters
- `bot_package.json` — package manifest

Recommended procedure:

1. Download the release asset `poker_bot-best-now-4889451d4f1c.zip`.
2. Verify its SHA-256 checksum shown below.
3. Extract the ZIP without adding or removing files.
4. Run `bot.py` as the entrypoint with the other three files in the same directory.

If the tournament system ingests the GitHub repository instead of the ZIP, clone
or download the **whole repository**. Do not download or submit only the raw
`bot.py` file, because that incomplete package will fail at runtime.

## Team and contact

- **Team:** Luigi and Mario
- **Team leader / submitter:** Tejaswi B. Teggihalli
- **Email:** tejaswiteggihalli17@gmail.com
- **Unstop profile:** https://unstop.com/u/tejasteg4499

Please use the contact information above if ownership, team mapping, or package
handling needs clarification.

## Verified artifact

- Entrypoint: `bot.py`
- Runtime: Python 3.11 standard library only
- No pip installation required
- No network, GPU, or writable package filesystem required
- Runtime package SHA-256: `4889451d4f1c5467b7e45779a591bfbfc7157ffb00c28be7ea050a89a7f08fe4`
- Release ZIP SHA-256: `0f5057a26a9713c8afe71a5b87d21ecb7eeba5e62f9c325e40768acc54365701`

This exact package passed final confirmation in the tournament-style Docker
sandbox: 1 vCPU, 1 GiB RAM, no network, and read-only package files. Experimental
challengers and benchmarking code are intentionally excluded from this repository.
