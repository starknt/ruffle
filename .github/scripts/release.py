#!/usr/bin/env python3

import os
import subprocess
import sys
from datetime import datetime
import json

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.realpath(os.path.join(SCRIPT_DIR, '../../'))


# ===== Utilities ==========================================

def get_current_time_version():
    now = datetime.now()
    return f'{now.year}.{now.month}.{now.day}'


def get_tag_name(version):
    if '-nightly.' in version:
        # TODO Nightly versions use a different tag syntax, unify it.
        return get_today_nightly_tag_name()

    return f'v{version}'


def get_today_nightly_tag_name():
    now = datetime.now()
    current_time_dashes = now.strftime('%Y-%m-%d')
    tag_name = f'nightly-{current_time_dashes}'
    return tag_name


def github_output(variable, value):
    line = f'{variable}={value}'
    print(line)
    if 'GITHUB_OUTPUT' in os.environ:
        with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
            f.write(line + '\n')


def log(msg):
    print(msg, file=sys.stderr)


# ===== Commands to execute ================================

def run_command(args, cwd=REPO_DIR):
    return subprocess.run(
        args,
        cwd=cwd,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.decode('utf-8')


def cargo_get_version():
    return run_command(['cargo', 'get', 'workspace.package.version']).strip()


def cargo_set_version(args):
    run_command(['cargo', 'set-version', '--exclude', 'swf', *args])


def gh_list_nightly_tags(repo, limit):
    tags_json = run_command([
        'gh', 'release', 'list',
        '--repo', repo,
        '--order', 'desc',
        '--limit', str(limit),
        '--json=tagName',
        '--jq', '.[] | select(.tagName | startswith("nightly-"))',
    ])
    for tag_json in tags_json.splitlines():
        tag = json.loads(tag_json)
        yield tag['tagName']


def gh_get_last_nightly_tag(repo):
    # Assume that the last nightly tag will be in the last 16 releases.
    # It's very unlikely we'll have 16 releases without a nightly.
    return next(gh_list_nightly_tags(repo, 16), None)


# ===== Commands ===========================================

def bump(release_type):
    """
    Bump the current version of Ruffle.
    """

    # Make sure the workspace is clean first.
    try:
        run_command(['git', 'diff', '--quiet'])
        run_command(['git', 'diff', '--cached', '--quiet'])
    except:
        log('git workspace is not clean, refusing to bump')
        raise

    current_version = cargo_get_version()
    log(f'Current version: {current_version}')

    if release_type in ['major', 'minor', 'patch']:
        # Those are standard bumps, we can just bump it.
        cargo_set_version(['--bump', release_type])

        version = cargo_get_version()

    elif release_type == 'nightly':
        # Nightly is our custom pre-release version. We basically get the next
        # minor version (by bumping it and resetting) and add suffix manually
        # (https://semver.org/#spec-item-9).

        log('Bumping minor version to get the next planned version')
        cargo_set_version(['--bump', 'minor'])
        next_planned_version = cargo_get_version()
        run_command(['git', 'reset', '--hard', 'HEAD'])

        log(f'Next planned version is {next_planned_version}')

        nightly_version = f'{next_planned_version}-nightly.{get_current_time_version()}'
        cargo_set_version([nightly_version])

        version = cargo_get_version()
    else:
        raise Exception(f'Unsupported release type: {release_type}')

    github_output('current-version', current_version)
    github_output('version', version)


def commit():
    commit_message = f'Release {cargo_get_version()}'
    run_command(['git', 'add', '--update'])
    run_command([
        'git',
        '-c', 'user.name=RuffleBuild',
        '-c', 'user.email=ruffle@ruffle.rs',
        'commit',
        '-m', commit_message,
    ])


def tag_and_push(remote):
    version = cargo_get_version()
    tag_name = get_tag_name(version)
    run_command(['git', 'tag', tag_name])
    run_command(['git', 'push', remote, 'tag', tag_name])
    github_output('tag_name', tag_name)


def release(repo):
    """
    Create a release of Ruffle on GitHub.
    """

    version = cargo_get_version()
    tag_name = get_tag_name(version)

    # When there's a "-" in version it's a pre-release version.
    # (Except for versions with a build suffix, but we don't support those.)
    is_pre_release = '-' in version

    notes_start_tag = None
    release_options = []
    release_name = f'Release {version}'

    if is_pre_release:
        release_options += ['--prerelease']

        if '-nightly.' in version:
            # Nightly-specific stuff.
            now = datetime.now()
            current_time_dashes = now.strftime('%Y-%m-%d')

            # For nightly, we do detached tags, and we need to specify the start
            # tag explicitly for generated notes to work.
            notes_start_tag = gh_get_last_nightly_tag(repo)

            release_name = f'Nightly {current_time_dashes}'
            release_options += ['--generate-notes']
    else: # Not a pre release.
        # For stable release trust GitHub's generation tool.
        release_options += ['--generate-notes']

    if notes_start_tag is not None:
        log(f'Using {notes_start_tag} as start tag for notes')
        release_options += ['--notes-start-tag', notes_start_tag]

    run_command([
        'gh', 'release', 'create', tag_name,
        '--repo', repo,
        '--title', release_name,
        '--verify-tag',
        *release_options,
    ])

    github_output('tag_name', tag_name)


def main():
    cmd = sys.argv[1]
    log(f'Running command {cmd}')
    if cmd == 'bump':
        release_type = sys.argv[2]
        bump(release_type)
    elif cmd == 'commit':
        commit()
    elif cmd == 'tag-and-push':
        remote = sys.argv[2]
        tag_and_push(remote)
    elif cmd == 'release':
        repo = sys.argv[2]
        release(repo)


if __name__ == '__main__':
    main()
