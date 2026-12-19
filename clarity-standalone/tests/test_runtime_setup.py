"""Downloaded checkouts install verified native files without host paths."""
import _bootstrap
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from clarity import cli
from clarity.paths import ROOT
from tools.install_nuxmv import install


class SetupTests(unittest.TestCase):
    def fixture(self,root):
        body=b'#!/bin/sh\nexit 0\n'
        stream=io.BytesIO()
        with tarfile.open(fileobj=stream,mode='w:xz') as archive:
            entry=tarfile.TarInfo('release/bin/nuXmv');entry.size=len(body)
            archive.addfile(entry,io.BytesIO(body))
        data=stream.getvalue()
        manifest={'releases':{'Linux-x86_64':{'url':'https://example.invalid/release.tar.xz',
            'sha256':hashlib.sha256(data).hexdigest(),
            'files':[{'member':'release/bin/nuXmv','destination':'libexec/nuXmv',
                      'sha256':hashlib.sha256(body).hexdigest()}]}}}
        path=root/'manifest.json';path.write_text(json.dumps(manifest))
        return path,data,body

    @patch('tools.install_nuxmv.platform.system',return_value='Linux')
    @patch('tools.install_nuxmv.platform.machine',return_value='x86_64')
    def test_install_checks_content_and_repairs_corrupted_local_binary(self,*unused):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest,data,body=self.fixture(root);destination=root/'tool'
            with patch('tools.install_nuxmv.urllib.request.urlopen',return_value=io.BytesIO(data)) as download:
                install(destination,manifest)
                self.assertEqual(download.call_count,1)
            target=destination/'libexec/nuXmv'
            self.assertEqual(target.read_bytes(),body)
            self.assertTrue(target.stat().st_mode & 0o111)
            with patch('tools.install_nuxmv.urllib.request.urlopen') as download:
                install(destination,manifest);download.assert_not_called()
            target.write_bytes(b'corrupted')
            with patch('tools.install_nuxmv.urllib.request.urlopen',return_value=io.BytesIO(data)):
                install(destination,manifest)
            self.assertEqual(target.read_bytes(),body)

    @patch('tools.install_nuxmv.platform.system',return_value='Linux')
    @patch('tools.install_nuxmv.platform.machine',return_value='x86_64')
    def test_download_checksum_failure_does_not_install_binary(self,*unused):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest,_,_=self.fixture(root);destination=root/'tool'
            with patch('tools.install_nuxmv.urllib.request.urlopen',return_value=io.BytesIO(b'wrong release')):
                with self.assertRaisesRegex(RuntimeError,'checksum mismatch'):
                    install(destination,manifest)
            self.assertFalse((destination/'libexec/nuXmv').exists())

    def test_check_command_and_bundled_tool_selection_do_not_need_path(self):
        with patch('clarity.runtime.check_environment',return_value=0) as checker:
            self.assertEqual(cli.main(['--check']),0);checker.assert_called_once()
        with patch('shutil.which',return_value=None):
            args=cli.parser().parse_args(['--model','pendulum','--mode','prepare','--output','unused'])
        self.assertEqual(args.nuxmv,ROOT/'tools/nuxmv/bin/nuXmv')


class CompilerSetupTests(unittest.TestCase):
    def run_setup(self, *, compiler=False, package_manager=True, sudo=False,
                  uid='0', fail_install=False, fail_compiler=False):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);bin_dir=root/'bin';bin_dir.mkdir()
            (root/'setup.sh').write_bytes((ROOT/'setup.sh').read_bytes())
            log=root/'commands.jsonl'
            tool=bin_dir/'tool'
            tool.write_text(f'#!{sys.executable}\n'+'''import json, os, sys
from pathlib import Path
name=Path(sys.argv[0]).name
args=sys.argv[1:]
with open(os.environ['SETUP_TEST_LOG'],'a') as stream:
    stream.write(json.dumps([name,*args])+'\\n')
if name=='uname':
    print('Linux' if args==['-s'] else 'x86_64')
elif name=='dirname':
    print(Path(args[-1]).parent)
elif name=='id':
    print(os.environ['SETUP_TEST_UID'])
elif name=='sudo':
    os.execv(str(Path(sys.argv[0]).parent/args[0]),args)
elif name=='apt-get':
    if os.environ['SETUP_TEST_FAIL_INSTALL']=='1':
        sys.exit(1)
    if args==['install','-y','g++']:
        Path(sys.argv[0]).with_name('g++').symlink_to('tool')
elif name=='g++':
    sys.stdin.read()
    if os.environ['SETUP_TEST_FAIL_COMPILER']=='1':
        sys.exit(1)
elif name=='python' and args[:2]==['-m','venv']:
    target=Path(args[-1])/'bin';target.mkdir(parents=True)
    (target/'python').symlink_to(Path(sys.argv[0]).resolve().with_name('python'))
''')
            tool.chmod(0o755)
            names=['uname','dirname','id','python']
            if compiler:names.append('g++')
            if package_manager:names.append('apt-get')
            if sudo:names.append('sudo')
            for name in names:(bin_dir/name).symlink_to('tool')
            env=dict(os.environ,PATH=str(bin_dir),PYTHON=str(bin_dir/'python'),
                     SETUP_TEST_LOG=str(log),SETUP_TEST_UID=uid,
                     SETUP_TEST_FAIL_INSTALL=str(int(fail_install)),
                     SETUP_TEST_FAIL_COMPILER=str(int(fail_compiler)))
            result=subprocess.run(['/bin/sh',str(root/'setup.sh')],env=env,
                                  text=True,capture_output=True,timeout=15)
            calls=[json.loads(line) for line in log.read_text().splitlines()]
            return result,calls

    def test_existing_compiler_is_checked_without_package_installation(self):
        result,calls=self.run_setup(compiler=True,package_manager=False)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn(['g++','-std=c++17','-x','c++','-fsyntax-only','-'],calls)
        self.assertFalse(any(c[0] in ('apt-get','sudo') for c in calls))

    def test_missing_compiler_is_installed_as_root(self):
        result,calls=self.run_setup()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn(['apt-get','update'],calls)
        self.assertIn(['apt-get','install','-y','g++'],calls)
        self.assertTrue(any(c[0]=='g++' for c in calls))

    def test_missing_compiler_is_installed_through_sudo(self):
        result,calls=self.run_setup(uid='1000',sudo=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn(['sudo','apt-get','update'],calls)
        self.assertIn(['sudo','apt-get','install','-y','g++'],calls)

    def test_unsupported_package_manager_stops_with_install_instructions(self):
        result,calls=self.run_setup(package_manager=False)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('system package manager',result.stderr)
        self.assertFalse(any(c[1:3]==['-m','venv'] for c in calls))

    def test_missing_privileges_stop_before_environment_creation(self):
        result,calls=self.run_setup(uid='1000')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('root privileges or sudo',result.stderr)
        self.assertFalse(any(c[1:3]==['-m','venv'] for c in calls))

    def test_failed_installation_does_not_continue(self):
        result,calls=self.run_setup(fail_install=True)
        self.assertNotEqual(result.returncode,0)
        self.assertFalse(any(c[0]=='g++' or c[1:3]==['-m','venv'] for c in calls))

    def test_broken_compiler_stops_before_environment_creation(self):
        result,calls=self.run_setup(compiler=True,fail_compiler=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('cannot compile C++17',result.stderr)
        self.assertFalse(any(c[1:3]==['-m','venv'] for c in calls))
