"""Start a fresh Hermes/scorer service with explicit eval cancellation support.

    python -m molt.cli.eval_service --kind hermes --module trajectory_server -- serve ...
    python -m molt.cli.eval_service --kind scorer --module swe_grader.benchmark.server -- ...

Existing service-specific hooks can be installed with --setup module:function;
the callback receives the imported service module before its native entrypoint.
"""
import argparse
import importlib
import importlib.util
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('hermes', 'scorer'), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--module')
    source.add_argument('--file')
    parser.add_argument('--setup')
    parser.add_argument('service_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.module:
        module = importlib.import_module(args.module)
    else:
        spec = importlib.util.spec_from_file_location('_molt_eval_service', args.file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    if args.setup:
        setup_module, name = args.setup.rsplit(':', 1)
        getattr(importlib.import_module(setup_module), name)(module)
    from molt.integrations.eval_control import install_hermes_control, install_scorer_control
    (install_hermes_control if args.kind == 'hermes' else install_scorer_control)(module)
    forwarded = args.service_args
    if forwarded[:1] == ['--']:
        forwarded = forwarded[1:]
    sys.argv = [module.__file__, *forwarded]
    module.main()


if __name__ == '__main__':
    main()
