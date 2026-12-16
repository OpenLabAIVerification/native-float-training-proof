# Public export checks

The export checker reports separate `worktree_status` and `history_status` fields.
Each is `pass`, `blocked` or `not-scanned`. A blocked check exits with status 1.
Run these commands from the repository root.

## Check the files in a pull request

```bash
python3 -B tools/test_release_hygiene.py
python3 -B tools/public_export_check.py
```

The second command reads the current contents of tracked files. Use
`--include-untracked` locally to include nonignored files before staging.
CI can run these checks on a clean checkout, including a shallow clone.

## Review Git history separately

An edit to a file leaves the old version and the original commit metadata in
Git. Before publishing a repository, use a complete clone and repeat
`--history-ref` for each branch or tag you intend to publish.

```bash
python3 -B tools/public_export_check.py --history-only --history-ref HEAD
```

The checker inspects reachable file contents, including deleted files, and
flags author and committer addresses for review unless they use GitHub's
noreply format. It omits the addresses from the report. Review any historical
findings with the maintainers before publishing those refs. The checker never
rewrites commits, changes refs or contacts a hosting service.

To review only the changes introduced by a branch, set `BASE` to its base
commit and run the following in a complete clone.

```bash
python3 -B tools/public_export_check.py --history-only --history-ref HEAD --history-base "$BASE"
```

This excludes commits and objects reachable from the base. It lets reviewers
catch newly introduced metadata, even in files deleted later in the same PR.
Run the current-file check as well. A bounded review leaves the earlier
history unassessed.

## Preparing a clean release

Use the GitHub noreply address from your email settings for new commits in
the release checkout. A change to Git settings or a mailmap leaves existing
commit headers intact.

For an import with private history, start from a reviewed public base or a
new repository. Import the reviewed files in a fresh commit, then compare
the release tree with the reviewed tree. Check the full history of every
branch and tag that will be public. A normal merge brings both parents'
histories along.

A self-contained bundle of one reviewed branch gives reviewers a way to
inspect the exact public history offline. Verify the bundle in an empty
repository, check the included refs, and rerun the history scan there.
Do not use a mirror of the private repository as the release source.
Hosted pull request refs, forks and cached pages need separate review
before changing the visibility of an existing repository.

## Scope

The checker recognizes selected local paths, hostnames, personal email
domains, private keys, credential filenames and pre-migration identifiers.
It opens ZIP and gzip files within size and nesting limits. Commit messages,
tag metadata, every historical filename, other archive formats, ignored
files, external artifacts and hosted copies require separate review.
