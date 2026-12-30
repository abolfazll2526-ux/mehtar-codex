import argparse,sys
from . import __version__,preflight,state,manifest
from .contracts import encode

FUTURE=('analyze','compare-takes','propose-cuts','export','evaluate')
def main():
    if sys.argv[1:2] and sys.argv[1] in FUTURE:
        print('NOT_ASSESSED')
        return 2
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--version',action='version',version=__version__)
    sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('preflight')
    a.add_argument('--input-root',required=True)
    a.add_argument('--output-root',required=True)
    a.add_argument('--fixture-only',action='store_true')
    sub.add_parser('status').add_argument('--output-root',default='workspace/phase0')
    sub.add_parser('verify-manifest').add_argument('--manifest',required=True)
    b=sub.add_parser('ingest')
    b.add_argument('--input-root',required=True)
    b.add_argument('--output-root',required=True)
    v=sub.add_parser('verify-ingest')
    v.add_argument('--output-root',required=True)
    v.add_argument('--input-root')
    args=p.parse_args()
    try:
        if args.cmd=='verify-ingest':
            from .verify_ingest import verify
            s=dict(status='EXECUTED_PASS',verified=verify(args.output_root,args.input_root))
        elif args.cmd=='ingest':
            from .ingest import ingest
            s=ingest(args.input_root,args.output_root)
        elif args.cmd=='preflight':
            s=preflight.run(args.input_root,args.output_root,manifest.SYN if args.fixture_only else 'PROJECT_INPUTS')
        elif args.cmd=='status':
            s=state.read(args.output_root)
        else:
            m=manifest.verify(args.manifest)
            s=dict(scope=m['core']['scope'],status=manifest.PASS if state.ready(m) else 'BLOCKED',core_sha256=m['core_sha256'])
        print(encode(s).decode())
        return 0 if s['status']==manifest.PASS else 1
    except Exception as e:
        print('BLOCKED',type(e).__name__,file=sys.stderr)
        return 1
