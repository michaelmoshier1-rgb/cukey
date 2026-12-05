name: record
on:
  workflow_dispatch:
  schedule:
    - cron: "7,22,37,52 * * * *"   # backup timer; cron-job.org is the main trigger
permissions:
  contents: write
concurrency:
  group: cukey
  cancel-in-progress: false
jobs:
  run:
    runs-on: ubuntu-latest
    timeout-minutes: 20
    steps:
      - uses: actions/checkout@v4
        with:
          ref: main          # the latest data when the run starts, not when it was queued
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -r requirements.txt
      - name: Record lines, grade, model, page
        env:
          TZ: America/New_York
        run: python -m vault.run
      - name: Save
        run: |
          git config user.name "cukey-bot"
          git config user.email "cukey-bot@users.noreply.github.com"
          mkdir -p data exports && touch exports/.gitkeep
          git add data docs exports
          git commit -m "record $(date -u +%Y-%m-%dT%H:%MZ)" || echo "no changes"
          git pull --rebase -X theirs || true   # on a clash, keep this (newest) run's data
          git push
