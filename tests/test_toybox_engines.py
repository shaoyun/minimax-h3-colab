import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

MINIMAX_ROOT = pathlib.Path(__file__).resolve().parents[1]
COLABSTUDIO_TEMPLATES = pathlib.Path('/Users/shaoyun/works/ColabStudio/templates')


def load_toybox_server(tmpdir):
    os.environ['H3TOYBOX_DATA'] = str(tmpdir)
    os.environ['H3TOYBOX_SECRETS'] = str(pathlib.Path(tmpdir) / 'secrets.json')
    spec = importlib.util.spec_from_file_location('toybox_server_test', MINIMAX_ROOT / 'toybox' / 'server.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.LIBRARY.mkdir(parents=True, exist_ok=True)
    mod.OUTPUTS.mkdir(parents=True, exist_ok=True)
    return mod


def load_module(name, path):
    if str(COLABSTUDIO_TEMPLATES) not in sys.path:
        sys.path.insert(0, str(COLABSTUDIO_TEMPLATES))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ToyboxMultiEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.srv = load_toybox_server(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_capabilities_matrix(self):
        c_prism = self.srv.engine_capabilities({'engine_variant': 'prism', 'image': {'installed': True}})
        self.assertTrue(c_prism['supports_lora_intensity'])
        self.assertFalse(c_prism['supports_zero_vae'])
        self.assertTrue(c_prism['supports_image_tab'])

        c_dwd = self.srv.engine_capabilities({'engine_variant': 'dwd'})
        self.assertFalse(c_dwd['supports_lora_intensity'])
        self.assertTrue(c_dwd['supports_zero_vae'])
        self.assertTrue(c_dwd['supports_refine_vae'])
        self.assertTrue(c_dwd['supports_attention_backend'])
        self.assertFalse(c_dwd['supports_image_tab'])

        c_tela = self.srv.engine_capabilities({'engine_variant': 'tela'})
        self.assertTrue(c_tela['supports_zero_vae'])
        self.assertFalse(c_tela['supports_attention_backend'])
        self.assertFalse(c_tela['supports_local_rewriter'])

    def test_dwd_workflow_dual_decode_and_modes(self):
        cfg = self.srv.load_config()
        cfg['engine_variant'] = 'dwd'
        cfg['comfy_input_dir'] = str(self.root)
        chosen = {
            'image': [{'id': 'i1', 'comfy_name': 'a.png'}],
            'video': [],
            'audio': [],
        }
        with mock.patch.object(self.srv, 'has_chunk_ffn', return_value=True), \
             mock.patch.object(self.srv, 'has_attention_backend_node', return_value=True):
            wf_zero, seed, steps, low, dec = self.srv.build_dwd_generate(
                cfg, 'hello <Picture 1>', chosen, 'Ref2VA',
                {'seconds': 5, 'dwd_mode': '2+1', 'decode_mode': 'zero_vae', 'seed': 123},
                (1920, 1088),
            )
            self.assertEqual((steps, low, dec, seed), (3, 2, 'zero_vae', 123))
            self.assertEqual(wf_zero['dwd_dec']['class_type'], 'DWDUltraFrameDecode')
            self.assertEqual(wf_zero['dwd_cfg']['inputs']['mode'], '2+1 Fast (3 steps — Recommended)')
            self.assertIn('401', wf_zero)
            self.assertEqual(wf_zero['401']['inputs']['chunks'], 2)
            self.assertFalse(wf_zero['dwd_l']['inputs']['enable_sparse_attention'])

            wf_full, seed2, steps2, low2, dec2 = self.srv.build_dwd_generate(
                cfg, 'hello <Picture 1>', chosen, 'Ref2VA',
                {'seconds': 5, 'dwd_mode': '3+1', 'decode_mode': 'full_vae', 'seed': 123},
                (1920, 1088),
            )
            self.assertEqual((steps2, low2, dec2, seed2), (4, 3, 'full_vae', 123))
            self.assertEqual(wf_full['dwd_dec']['class_type'], 'VAEDecode')
            self.assertEqual(wf_full['dwd_cfg']['inputs']['mode'], '3+1 Cinema (4 steps — Max Quality)')

    def test_tela_payload_and_vram_guard(self):
        cfg = self.srv.load_config()
        cfg['engine_variant'] = 'tela'
        cfg['accelerator'] = 'L4'
        cfg['gpu_vram_gib'] = 8.0
        img_file = self.root / 'k1.png'
        img_file.write_bytes(b'x')
        chosen = {'image': [{'id': 'i1', 'path': str(img_file), 'comfy_name': 'k1.png'}], 'video': [], 'audio': []}

        payload, seed, steps, _, dec_mode, wp, elig, reason = self.srv.build_tela_video_payload(
            cfg, 'detailed prompt', chosen, 'I2VA',
            {'seconds': 5, 'decode_mode': 'zero_vae', 'seed': 77},
            (1920, 1088),
        )
        # 8 GiB VRAM < 1080p single-window threshold -> auto fallback to full_vae with same 4-step adapter
        self.assertEqual(dec_mode, 'full_vae')
        self.assertIn('自动切换完整 VAE', reason)
        self.assertIn('lora=pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors:1.0', payload['options'])
        self.assertFalse(any(o.startswith('dwd-adapter=') for o in payload['options']))

        cfg['gpu_vram_gib'] = 22.5
        payload2, _, _, _, dec_mode2, wp2, elig2, reason2 = self.srv.build_tela_video_payload(
            cfg, 'detailed prompt', chosen, 'I2VA',
            {'seconds': 5, 'decode_mode': 'zero_vae', 'seed': 77},
            (1920, 1088),
            out_path=self.root / '.tmp.mp4',
        )
        self.assertEqual((dec_mode2, wp2, elig2, reason2), ('zero_vae', 'tela:pih3_1_5_4step', True, ''))
        self.assertIn('dwd-adapter=pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors', payload2['options'])
        self.assertTrue(payload2['out'].endswith('.mp4'))

        # Empty Ref2VA falls back to T2VA Pi-H3 1.5; pure extend routes to I2VA first_frame Pi-H3 1.5
        payload_empty, *_ = self.srv.build_tela_video_payload(
            cfg, 'pure text prompt', {'image': [], 'video': [], 'audio': []}, 'Ref2VA',
            {'seconds': 5, 'decode_mode': 'zero_vae', 'seed': 91},
            (1280, 720),
        )
        self.assertEqual(payload_empty['model'], 'minimax_h3_fl2va_pruned_int8_convrot.safetensors')
        self.assertNotIn('refs', payload_empty)
        self.assertIn('dwd-adapter=pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors', payload_empty['options'])

        ext_img = self.root / 'ext_last.jpg'
        ext_img.write_bytes(b'jpg')
        payload_ext, *_ = self.srv.build_tela_video_payload(
            cfg, 'continue prompt',
            {'image': [{'id': 'last_1', 'path': str(ext_img), 'extend_frame': True}], 'video': [], 'audio': []},
            'Ref2VA', {'seconds': 5, 'decode_mode': 'zero_vae', 'seed': 92}, (1280, 720),
            src_job={'tail_name': 'tail.mp4', 'first_frame_path': str(ext_img)},
        )
        self.assertEqual(payload_ext['first_frame'], str(ext_img))
        self.assertEqual(payload_ext['model'], 'minimax_h3_fl2va_pruned_int8_convrot.safetensors')

        cfg['accelerator'] = 'G4'
        payload_r2v, *_ = self.srv.build_tela_video_payload(
            cfg, 'swap <Picture 1>', chosen, 'Ref2VA',
            {'seconds': 5, 'decode_mode': 'zero_vae', 'seed': 88},
            (1280, 720),
        )
        self.assertEqual(payload_r2v['model'], 'minimax-h3-ref2va-nvfp4.safetensors')
        self.assertIn('lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch', payload_r2v['options'])
        self.assertIn('ref-cache=auto', payload_r2v['options'])

    def test_dwd_extend_wires_stage2_motion_context_and_guards_capabilities(self):
        cfg = self.srv.load_config()
        cfg['engine_variant'] = 'dwd'
        cfg['comfy_input_dir'] = str(self.root)
        chosen = {'image': [{'id': 'i1', 'comfy_name': 'a.png'}], 'video': [], 'audio': []}
        with mock.patch.object(self.srv, 'has_chunk_ffn', return_value=False), \
             mock.patch.object(self.srv, 'has_attention_backend_node', return_value=True):
            wf_ext, *_ = self.srv.build_dwd_generate(
                cfg, 'continue shot', chosen, 'Ref2VA',
                {'seconds': 5, 'dwd_mode': '2+1', 'decode_mode': 'zero_vae', 'seed': 55},
                (1280, 720), src_job={'tail_name': 'tail.mp4'},
            )
        self.assertIn('mc', wf_ext)
        self.assertIn('mc2', wf_ext)
        self.assertEqual(wf_ext['dwd_g1']['inputs']['conditioning'], ['mc', 0])
        self.assertEqual(wf_ext['dwd_g2']['inputs']['conditioning'], ['mc2', 0])
        self.assertEqual(wf_ext['mt']['inputs']['trim_frames'], ['mc2', 1])

        for variant in ('dwd', 'tela'):
            cfg_v = self.srv.load_config()
            cfg_v['engine_variant'] = variant
            cfg_v['image']['installed'] = False
            cfg_v['rewriter']['provider'] = 'local'
            with self.assertRaises(ValueError):
                self.srv.generate_image(cfg_v, {'prompt': 'cat', 'mode': 'image'})
            with self.assertRaises(ValueError):
                self.srv.rewrite(cfg_v, {'prompt': 'cat', 'mode': 'text', 'seconds': 5, 'tray': []})

    def test_refine_guard_blocks_2step_and_runs_worker(self):
        cfg = self.srv.load_config()
        cfg['engine_variant'] = 'tela'
        jobs = [
            {
                'id': 'j_2step', 'status': 'done', 'mode': 'text', 'task': 'T2VA',
                'engine': 'tela', 'engine_variant': 'tela', 'decode_mode': 'zero_vae',
                'weight_profile': 'tela:pih3_1_5_2step', 'refine_eligible': True, 'steps': 2,
                'prompt': 'hi', 'final_prompt': 'hi', 'seed': 99, 'aspect': '16:9',
                'resolution': '720P', 'seconds': 5, 'tray': [],
            },
            {
                'id': 'j_4step', 'status': 'done', 'mode': 'text', 'task': 'T2VA',
                'engine': 'tela', 'engine_variant': 'tela', 'decode_mode': 'zero_vae',
                'weight_profile': 'tela:pih3_1_5_4step', 'refine_eligible': True, 'steps': 4,
                'prompt': 'hi', 'final_prompt': 'detailed', 'seed': 4242, 'aspect': '16:9',
                'resolution': '1080P', 'seconds': 5, 'tray': [],
            },
        ]
        self.srv.save_json(self.srv.JOBS_PATH, jobs)

        with self.assertRaises(ValueError):
            self.srv.refine_job(cfg, 'j_2step')

        captured = {}
        def fake_render_req(_cfg, method, path, payload=None, timeout=60):
            captured['method'] = method
            captured['path'] = path
            captured['payload'] = payload
            pathlib.Path(payload['out']).write_bytes(b'ftypmp42refined')
            return {'ok': True, 'wall_ms': 9500.0, 'decode_ms': 3200.0}

        with mock.patch.object(self.srv, 'tela_request', side_effect=fake_render_req):
            refined = self.srv.refine_job(cfg, 'j_4step')
            self.srv._TELA_QUEUE.join()

        self.assertEqual(captured['method'], 'POST')
        self.assertEqual(captured['path'], '/render')
        self.assertEqual(refined['seed'], 4242)
        self.assertEqual(refined['decode_mode'], 'full_vae')
        self.assertEqual(refined['refined_from'], 'j_4step')
        self.assertIn('lora=pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors:1.0', captured['payload']['options'])

        saved_jobs = {j['id']: j for j in self.srv.load_json(self.srv.JOBS_PATH, [])}
        done_job = saved_jobs[refined['id']]
        self.assertEqual(done_job['status'], 'done')
        self.assertTrue((self.srv.OUTPUTS / done_job['local_video']).is_file())
        saved_stats = self.srv.load_json(self.srv.STATS_PATH, {})
        self.assertIn('tela:full_vae', saved_stats.get('buckets', {}))

    def test_supervisor_tela_binary_selector_and_is_busy(self):
        import shutil
        sup_dir = self.root / 'sup'
        sup_dir.mkdir()
        for fname in ('toybox_supervisor.py', 'studio_progress.py'):
            shutil.copy2(COLABSTUDIO_TEMPLATES / fname, sup_dir / fname)
        shutil.copy2(COLABSTUDIO_TEMPLATES / 'toybox-lock.json', sup_dir / 'lock.json')
        (sup_dir / 'deployment.json').write_text(json.dumps({
            'id': 'svc1', 'binding': 'b1', 'variant': 'tela', 'accelerator': 'L4'
        }), encoding='utf-8')
        if str(sup_dir) not in sys.path:
            sys.path.insert(0, str(sup_dir))
        try:
            sup = load_module('toybox_sup_behavior_test', sup_dir / 'toybox_supervisor.py')
            args = sup.build_tela_args('/tmp/tela', accelerator='L4')
            self.assertIn('--allow-legacy-render', args)
            self.assertIn('--allow-local-paths', args)

            import io, tarfile
            downloaded = []
            def fake_dl(url, dst, expected_sha256=None, timeout=120, executable=False):
                downloaded.append(url)
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode='w:gz') as tf:
                    data = b'#!/bin/sh\necho tela\n'
                    ti = tarfile.TarInfo('tela')
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
                pathlib.Path(dst).write_bytes(buf.getvalue())
            with mock.patch.object(sup, 'download_file_atomic', side_effect=fake_dl):
                sup.ensure_tela_binary(driver_major=580)
                self.assertTrue(downloaded[-1].endswith('-cu134.tar.gz'))
                self.assertTrue((sup_dir / 'tela_bin' / 'tela').is_file())
                sup.ensure_tela_binary(driver_major=570)
                self.assertTrue(downloaded[-1].endswith('-cu128.tar.gz'))

            # is_busy: detect jobs_in_progress on /health, and long-running (>120s) tela jobs
            def fake_fetch_busy(url):
                if url.endswith('/health'):
                    return {'ok': True, 'ready': True, 'jobs_queued': 0, 'jobs_in_progress': 1}
                return []
            with mock.patch.object(sup, 'fetch', side_effect=fake_fetch_busy):
                self.assertTrue(sup.is_busy())

            def fake_fetch_old_tela_job(url):
                if url.endswith('/health'):
                    return {'ok': True, 'ready': True, 'jobs_queued': 0, 'jobs_in_progress': 0}
                if url.endswith('/api/jobs'):
                    return [{'id': 'tela_abc', 'engine': 'tela', 'status': 'running', 'created': 1.0}]
                return []
            with mock.patch.object(sup, 'fetch', side_effect=fake_fetch_old_tela_job), \
                 mock.patch.object(sup, 'proc_start_epoch', return_value=None):
                self.assertTrue(sup.is_busy())
        finally:
            if str(sup_dir) in sys.path:
                sys.path.remove(str(sup_dir))

    def test_stats_bucketing_and_download_selector(self):
        dl = load_module('toybox_download_test', COLABSTUDIO_TEMPLATES / 'toybox_download.py')
        lock = json.loads((COLABSTUDIO_TEMPLATES / 'toybox-lock.json').read_text(encoding='utf-8'))

        p_files, p_dir = dl.select_models(lock, 'prism', 'L4')
        self.assertEqual(len(p_files), 16)
        self.assertEqual(str(p_dir), 'ComfyUI/models')

        d_files, d_dir = dl.select_models(lock, 'dwd', 'L4')
        self.assertEqual(len(d_files), 6)
        self.assertEqual(str(d_dir), 'ComfyUI/models')

        tl_files, tl_dir = dl.select_models(lock, 'tela', 'L4')
        tg_files, _ = dl.select_models(lock, 'tela', 'G4')
        self.assertEqual(str(tl_dir), 'tela_models')
        self.assertTrue(any('ref2va-int4' in x['file'] for x in tl_files))
        self.assertFalse(any('ref2va-nvfp4' in x['file'] for x in tl_files))
        self.assertTrue(any('ref2va-nvfp4' in x['file'] for x in tg_files))
        self.assertFalse(any('ref2va-int4' in x['file'] for x in tg_files))

        # Bucketed stats isolation
        self.srv.save_json(self.srv.STATS_PATH, dict(self.srv.DEFAULT_STATS))
        j_dwd = {'engine_variant': 'dwd', 'decode_mode': 'zero_vae', 'width': 1920, 'height': 1088, 'seconds': 5, 'steps': 3, 'transition_step': 2}
        st_dwd = {'started': 100.0, 'finished': 115.0, 'steps': [(105.0, 1), (108.0, 2), (114.0, 3)]}
        self.srv.learn(j_dwd, st_dwd)
        saved = self.srv.load_json(self.srv.STATS_PATH, {})
        self.assertIn('dwd:zero_vae', saved['buckets'])
        self.assertEqual(saved['post'], 16.0)  # prism legacy top-level untouched

    def test_openai_gateway_reads_local_video(self):
        oa = load_module('toybox_openai_test', COLABSTUDIO_TEMPLATES / 'toybox_openai.py')
        local_mp4 = self.srv.OUTPUTS / 'tela_vid_1.mp4'
        local_mp4.write_bytes(b'ftypmp42')
        gw = oa.OpenAIGateway(self.root, self.srv, mock.MagicMock())
        resolved = gw._ensure_cached_video_path(self.srv.load_config(), {'id': 'vid_1', 'local_video': 'tela_vid_1.mp4'})
        self.assertEqual(resolved.resolve(), local_mp4.resolve())

    def test_spark_attention_prism_dwd_image_and_probe(self):
        cfg = self.srv.load_config()
        cfg['comfy_input_dir'] = str(self.root)
        cfg['attention_backend'] = 'spark'
        self.srv._SPARSE_NODE_STATE.update({'present': False, 'spark': False, 'text_and_audio': False})
        self.srv._ATTN_NODE_STATE['ok'] = True

        # 1. Negative probe must not stick; subsequent probe detects spark-attn & text_and_audio
        sparse_obj = {
            'BlockSparseAttention': {
                'input': {
                    'required': {
                        'selection': ['COMFY_DYNAMICCOMBO_V3', {'options': [{'key': 'spark-attn'}, {'key': 'sol-attn'}]}],
                        'sink_conditioning': [['exact_kv', 'exact_kv_and_rows', 'text_and_audio', 'off']],
                    }
                }
            }
        }
        probes = [{}, sparse_obj]
        with mock.patch.object(self.srv, 'comfy', side_effect=lambda *a, **kw: probes.pop(0)):
            self.assertFalse(self.srv.probe_sparse_attention(cfg)['present'])
            caps = self.srv.probe_sparse_attention(cfg)
            self.assertEqual(caps, {'present': True, 'spark': True, 'text_and_audio': True})

        # 2. PRISM Ref2VA with reference video -> 331 uses comfy_kitchen, 332 uses spark-attn + text_and_audio (no selection.tau)
        with mock.patch.object(self.srv, 'has_chunk_ffn', return_value=True), \
             mock.patch.object(self.srv, 'has_attention_backend_node', return_value=True), \
             mock.patch.object(self.srv, 'probe_sparse_attention', return_value=caps):
            chosen_vid = {'image': [{'id': 'i1', 'comfy_name': 'a.png'}], 'video': [{'id': 'v1', 'comfy_name': 'v.mp4', 'has_audio': False}], 'audio': []}
            wf_prism, _ = self.srv.build_generate(cfg, 'prompt <Picture 1>', chosen_vid, 'Ref2VA', {'seconds': 5, 'seed': 1}, (1920, 1088))
            self.assertEqual(wf_prism['401']['inputs']['chunks'], 2)
            self.assertEqual(wf_prism['331']['inputs']['attention'], 'comfy_kitchen')
            self.assertEqual(wf_prism['332']['class_type'], 'BlockSparseAttention')
            self.assertEqual(wf_prism['332']['inputs']['selection'], 'spark-attn')
            self.assertEqual(wf_prism['332']['inputs']['selection.keep_percent'], 20.0)
            self.assertNotIn('selection.tau', wf_prism['332']['inputs'])
            self.assertEqual(wf_prism['332']['inputs']['sink_conditioning'], 'text_and_audio')

            # Single image Ref2VA & T2VA -> exact_kv_and_rows
            chosen_1 = {'image': [{'id': 'i1', 'comfy_name': 'a.png'}], 'video': [], 'audio': []}
            wf_1img, _ = self.srv.build_generate(cfg, 'prompt <Picture 1>', chosen_1, 'Ref2VA', {'seconds': 5, 'seed': 2}, (1280, 720))
            self.assertEqual(wf_1img['332']['inputs']['sink_conditioning'], 'exact_kv_and_rows')

            # 3+ images -> text_and_audio
            chosen_3 = {'image': [{'id': f'i{k}', 'comfy_name': f'{k}.png'} for k in range(3)], 'video': [], 'audio': []}
            wf_3img, _ = self.srv.build_generate(cfg, 'prompt', chosen_3, 'Ref2VA', {'seconds': 5, 'seed': 3}, (1280, 720))
            self.assertEqual(wf_3img['332']['inputs']['sink_conditioning'], 'text_and_audio')

            # 3. DWD spark vs comfy_kitchen fallback
            cfg_dwd = dict(cfg, engine_variant='dwd')
            wf_dwd_spark, *_ = self.srv.build_dwd_generate(
                cfg_dwd, 'prompt', chosen_3, 'Ref2VA',
                {'seconds': 5, 'dwd_mode': '2+1', 'decode_mode': 'zero_vae', 'seed': 4}, (1920, 1088),
            )
            self.assertFalse(wf_dwd_spark['dwd_l']['inputs']['enable_sparse_attention'])
            self.assertEqual(wf_dwd_spark['401']['inputs']['chunks'], 2)
            self.assertEqual(wf_dwd_spark['331']['inputs']['attention'], 'comfy_kitchen')
            self.assertEqual(wf_dwd_spark['332']['inputs']['selection'], 'spark-attn')
            self.assertEqual(wf_dwd_spark['332']['inputs']['dense_blocks'], '0, 1')
            self.assertEqual(wf_dwd_spark['332']['inputs']['start_percent'], 0.0)
            self.assertEqual(wf_dwd_spark['332']['inputs']['sink_conditioning'], 'text_and_audio')
            self.assertEqual(wf_dwd_spark['dwd_g1']['inputs']['model'], ['332', 0])

            cfg_dwd['attention_backend'] = 'comfy_kitchen'
            wf_dwd_sol, *_ = self.srv.build_dwd_generate(
                cfg_dwd, 'prompt', chosen_1, 'Ref2VA',
                {'seconds': 5, 'dwd_mode': '2+1', 'decode_mode': 'zero_vae', 'seed': 5}, (1280, 720),
            )
            self.assertEqual(wf_dwd_sol['332']['inputs']['selection'], 'sol-attn')
            self.assertEqual(wf_dwd_sol['332']['inputs']['selection.tau'], 1.0)
            self.assertEqual(wf_dwd_sol['332']['inputs']['dense_blocks'], '0, 1')

            # 4. Image graph uses comfy_kitchen when attention_backend=spark
            with mock.patch.object(self.srv, 'library_index', return_value=[]):
                img_cfg = json.loads(json.dumps(self.srv.DEFAULT_CONFIG))
                img_cfg['attention_backend'] = 'spark'
                img_cfg['image']['engine'] = 'ph3'
                g_img = self.srv.image_graph(img_cfg, 'cat', 1024, 1024, [], 9)
                self.assertEqual(g_img['iattn']['inputs']['attention'], 'comfy_kitchen')

        # 5. Older ComfyUI without spark-attn keeps sol-attn in PRISM
        with mock.patch.object(self.srv, 'has_chunk_ffn', return_value=False), \
             mock.patch.object(self.srv, 'has_attention_backend_node', return_value=True), \
             mock.patch.object(self.srv, 'probe_sparse_attention', return_value={'present': True, 'spark': False, 'text_and_audio': False}):
            wf_old, _ = self.srv.build_generate(cfg, 'prompt', {'image': [], 'video': [], 'audio': []}, 'T2VA', {'seconds': 5, 'seed': 6}, (1280, 720))
            self.assertEqual(wf_old['332']['inputs']['selection'], 'sol-attn')
            self.assertEqual(wf_old['331']['inputs']['attention'], 'comfy_kitchen')


if __name__ == '__main__':
    unittest.main()
