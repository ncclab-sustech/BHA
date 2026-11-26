"""Packaging checks that need neither data, weights nor a GPU."""
import ast
import contextlib
import importlib.util
import io
from pathlib import Path
import unittest

from bha.cli import COMMANDS, main
from bha.paths import DATA_ROOT, MODELS_ROOT, OUTPUT_ROOT, PROJECT_ROOT, resolve_config, resolve_path
from bha.pipelines import reconstruction, retrieval
from bha.pipelines.datasets import DATASETS


def local_modules():
    for path in sorted((PROJECT_ROOT / 'bha').rglob('*.py')):
        yield path, ast.parse(path.read_text())


class PackageLayoutTest(unittest.TestCase):
    def test_all_commands_resolve_in_this_checkout(self):
        for module, _ in COMMANDS.values():
            spec = importlib.util.find_spec(module)
            self.assertIsNotNone(spec, module)
            self.assertTrue(Path(spec.origin).resolve().is_relative_to(PROJECT_ROOT))

    def test_help_is_available_without_loading_a_model(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(['--help'])
        for command in ('run-retrieval', 'run-reconstruction', 'train-retrieval-eeg', 'reconstruct'):
            self.assertIn(command, out.getvalue())

    def test_every_internal_import_exists(self):
        for path, tree in local_modules():
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                for name in names:
                    if name == 'bha' or name.startswith('bha.'):
                        self.assertIsNotNone(importlib.util.find_spec(name), f'{path}: {name}')

    def test_root_placeholders(self):
        self.assertEqual(resolve_path('${BHA_PRETRAINED_ROOT}/model.pt'), MODELS_ROOT / 'model.pt')
        self.assertEqual(resolve_path('${BHA_DATA_ROOT}/THINGS-EEG2'), DATA_ROOT / 'THINGS-EEG2')
        resolved = resolve_config({'a': ['${BHA_OUTPUT_ROOT}/runs/x', 3], 'b': 'relative/path'})
        self.assertEqual(resolved, {'a': [str(OUTPUT_ROOT / 'runs/x'), 3], 'b': 'relative/path'})

    def test_launchers_call_installed_modules(self):
        for dataset, spec in DATASETS.items():
            for recipe in spec.recipes:
                for protocol in spec.protocols:
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        retrieval.main(['--dataset', dataset, '--recipe', recipe, '--protocol', protocol,
                                        '--subjects', spec.subjects[0], '--seeds', '43', '--dry-run'])
                    text = out.getvalue()
                    self.assertIn('-m bha.training.pretrain', text)
                    self.assertIn('--seed 43', text)
                    self.assertEqual('bha.training.retrieval.trainer' in text,
                                     not (recipe == 'two-stage' and protocol == 'loso'))
                    for line in text.splitlines():
                        if line.startswith('['):
                            module = line.split(' -m ', 1)[1].split()[0]
                            self.assertIsNotNone(importlib.util.find_spec(module), module)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                reconstruction.main(['--dataset', dataset, '--subjects', spec.subjects[0], '--dry-run'])
            self.assertIn('three_stage/grouped/best_raw_top1.pt', out.getvalue())


if __name__ == '__main__':
    unittest.main()
