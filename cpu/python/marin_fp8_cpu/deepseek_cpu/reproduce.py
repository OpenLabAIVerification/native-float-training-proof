"""Launch this profile using the original pinned tiny-transformer environment."""
import argparse,json,os,pathlib,subprocess,sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence-root',type=pathlib.Path,required=True)
    options,arguments=parser.parse_known_args()
    if arguments[:1]==['--']: arguments=arguments[1:]
    if '--output' not in arguments: parser.error('pass runner arguments including --output after --')
    output=pathlib.Path(arguments[arguments.index('--output')+1]).resolve()
    settings=json.loads((options.evidence_root/'RUN_ENVIRONMENT.json').read_text())
    environment=os.environ.copy();environment.update(settings)
    repo=pathlib.Path(__file__).resolve().parents[3]
    environment['PYTHONPATH']=str(repo/'python')+os.pathsep+settings['PYTHONPATH']
    environment['XLA_FLAGS']='--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1'
    environment['JAX_COMPILATION_CACHE_DIR']=str(output.parent/'deepseek-jax-cache')
    environment['RAYON_NUM_THREADS']='4'
    command=[str(options.evidence_root/'.venv/bin/python'),'-m','marin_fp8_cpu.deepseek_cpu.runner',*arguments]
    return subprocess.call(command,env=environment)

if __name__=='__main__': raise SystemExit(main())
