"""Run one local timing job in the shared first-come, first-served GPU queue."""
import sys
import time

from bounded import lease, renderers


def main(command):
    if not command:
        raise SystemExit('usage: locked.py COMMAND [ARG ...]')
    started = time.monotonic()
    with lease(None, 'timing ' + command[0]) as batch:
        if renderers():
            print('other renderer active, timing cancelled', file=sys.stderr)
            return 75
        print(f'queued {time.monotonic() - started:.2f}s', file=sys.stderr)
        code, overlap = batch.run(command, 'timing')
        return code or (75 if overlap else 0)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
