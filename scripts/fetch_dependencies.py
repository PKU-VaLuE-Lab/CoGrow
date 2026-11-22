"""Fetch pinned simulator dependencies into each domain's third_party directory."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
DEPENDENCIES = {
    'craftax': (
        ('craftax', 'MichaelTMatthews/Craftax', 'c3c2e0d038c4e641f9481320c158f457f30c28f3'),
    ),
    'scalar': (
        ('scalar_upstream', 'renos/flow-rl', 'e0d940fc2b193d1d884038b8139d77cffbc7b6e2'),
        ('scalar_craftax', 'renos/Craftax', '96cd5e1706d02b09500e28d7498e635e578e4815'),
    ),
    'robocasa': (
        ('robocasa', 'robocasa/robocasa', '3443cdf3dd20f9ae8ed41adba442059b506891d0'),
        ('robosuite_robocasa', 'ARISE-Initiative/robosuite', '5ce6643f3092639d08f7b0f90ed1c6a84f50552c'),
    ),
    'minecraft': (
        ('MineStudio', 'CraftJarvis/MineStudio', '0e0d463fa5385bb0c75d8ef31c8bda3baadea2ce'),
        ('jarvis1', 'CraftJarvis/JARVIS-1', 'aa9bd97debee045cb35b37564c71dee4c465b9ad'),
        ('optimus1', 'iLearn-Lab/NeurIPS24-Optimus-1', '409356cc324a3bf64f31653c6bc0f926b672f19c'),
        ('xenon', 'ml-postech/XENON', '250e15d2da806f00a1123f5e7c33f8a6edbffbaa'),
    ),
    'language_table': (
        ('language-table', 'google-research/language-table', '42b319d46ec408cfe382cdbf45e71b6cf4be2900'),
    ),
}
PATCHES = {'MineStudio': 'minestudio.patch', 'language-table': 'language-table.patch'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=DEPENDENCIES)
    args = parser.parse_args()
    domain_root = ROOT / ('craftax' if args.domain == 'scalar' else args.domain)
    for name, repo, commit in DEPENDENCIES[args.domain]:
        destination = domain_root / 'third_party' / name
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout',
                        f'https://github.com/{repo}.git', str(destination)], check=True)
        subprocess.run(['git', '-C', str(destination), 'checkout', '--detach', commit], check=True)
        if name in PATCHES:
            subprocess.run(['git', '-C', str(destination), 'apply',
                            str(domain_root / 'third_party' / PATCHES[name])], check=True)
        if name == 'optimus1':
            graph = destination / 'src/optimus1/memories/graph.py'
            graph.write_text(graph.read_text().replace('recipes = os.listdir(self._recipe_dir)',
                                                       'recipes = sorted(os.listdir(self._recipe_dir))'))
    if args.domain == 'scalar':
        archives = domain_root / 'third_party/scalar_upstream/source_archives'
        archives.mkdir(exist_ok=True)
        for source, filename in (('scalar_upstream', 'flow-rl'), ('scalar_craftax', 'craftax-flow')):
            subprocess.run(['git', '-C', str(domain_root / 'third_party' / source),
                            'archive', '--format=tar.gz', f'--prefix={filename}/',
                            f'--output={archives / (filename + ".tar.gz")}', 'HEAD'], check=True)


if __name__ == '__main__':
    main()
