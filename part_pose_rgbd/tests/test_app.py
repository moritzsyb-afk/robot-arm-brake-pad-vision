from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import app as app_module
from app import (
    _json_safe,
    _schedule_detection,
    _result_reliable_for_stable_reuse,
    _stable_scene_metrics,
    app,
    background_is_compatible_capture,
    detection_height_range,
)


class WebSmokeTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_index_contains_workflow(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        text = response.get_data(as_text=True)
        self.assertIn("配方建立", text)
        self.assertNotIn("快速示教", text)
        self.assertIn("识别正反面与角度", text)
        self.assertIn("手动描绘零件轮廓", text)
        self.assertIn("mask_mode:'manual_contour'", text)
        self.assertNotIn('id="previewMaskBtn"', text)
        self.assertIn("passive:false", text)
        self.assertIn('id="recognitionArea"', text)
        self.assertLess(text.index('id="recognitionArea"'), text.index("<aside"))
        self.assertIn('id="liveStage"', text)
        self.assertIn('id="liveImage"', text)
        self.assertLess(text.index('id="liveStage"'), text.index('id="stage"'))
        self.assertIn(
            "#stage, #liveStage { position:relative; width:100%; "
            "aspect-ratio:1280 / 800;",
            text,
        )
        self.assertNotIn("height:min(420px,60vh)", text)
        self.assertIn("contain:layout paint", text)
        self.assertIn(".camera-view { min-width:0; overflow:hidden; }", text)
        self.assertIn("const maxHeight=Math.max(1,stage.clientHeight);", text)
        self.assertIn("startLivePreview();", text)
        self.assertIn("liveFitInitialized:false", text)
        self.assertIn(
            "if(state.liveFitInitialized)return;state.liveFitInitialized=true;"
            "resetLiveZoom();",
            text,
        )
        self.assertIn("wheelAdjustedZoom(oldZoom,event.deltaY)", text)
        self.assertNotIn("message('彩色实时预览已连接')", text)
        self.assertIn("仅下一次识别右侧定格帧", text)
        self.assertIn('class="replay-option"', text)
        self.assertNotIn('id="reuseCapture" type="checkbox" style="width:auto" checked', text)
        self.assertIn("frame_mode:replayFrozen?'frozen_capture':'live_current'", text)
        self.assertIn("if(state.detectBusy)return", text)
        self.assertIn("detectSerial!==state.detectSerial", text)
        self.assertIn("setSelectedRecipe(preferredReady?preferredManageRecipe", text)
        self.assertIn("if(data.recipe_id!==recipe)throw new Error", text)
        self.assertNotIn("识别将使用配方", text)
        self.assertIn("$('reuseCapture').checked=false;", text)
        self.assertIn("no-store", response.headers.get("Cache-Control", ""))
        capture_handler = text[text.index("$('captureBtn').onclick"):text.index("$('backgroundBtn').onclick")]
        self.assertNotIn("/api/camera/stream/stop", capture_handler)
        self.assertIn("selectDetection", text)
        self.assertIn("side-front", text)
        self.assertIn("side-back", text)
        self.assertIn('class="panel workspace-panel"', text)
        self.assertIn('class="ranking-column"', text)
        self.assertIn('id="rankingPanel" class="panel"', text)
        self.assertIn('id="rankingList" class="ranking-list"', text)
        self.assertIn("entry.z-base<=8+1e-9", text)
        self.assertIn("b.match-a.match||a.z-b.z||a.i-b.i", text)
        self.assertIn("sort((a,b)=>b.match-a.match||a.i-b.i)", text)
        self.assertIn("排序 ${entry.rank} · 框 #${leftNumbers.get(d.index)", text)
        self.assertIn("resultOrderedDetections().forEach(({d,displayNumber})", text)
        self.assertIn("displayNumber||detection.display_number||detection.index", text)
        self.assertIn('id="maxResultsPicker" class="limit-picker"', text)
        self.assertIn('id="maxResults" type="text" inputmode="numeric" value="20" readonly', text)
        self.assertIn('id="maxResultsMenu" class="limit-menu"', text)
        self.assertIn("grid-template-rows:repeat(10,32px)", text)
        self.assertIn("Math.min(11,Math.max(1,value-9))", text)
        self.assertIn("for(let value=start;value<start+10;value++)", text)
        self.assertIn("selectedMaxResults()+(event.deltaY>0?1:-1)", text)
        self.assertIn("max_results:selectedMaxResults()", text)
        self.assertNotIn('id="maxResultsOptions"', text)
        self.assertIn('class="lower-workspace"', text)
        lower_workspace = text[text.index('<div class="lower-workspace">'):text.index("</main>")]
        self.assertLess(lower_workspace.index('id="recognitionArea"'), lower_workspace.index('class="enrollment-column"'))
        management_style = text.split(".management-buttons button {", 1)[1].split("}", 1)[0]
        for rule in ("width:100%", "min-height:44px", "font-size:14px", "text-align:center", "white-space:normal"):
            self.assertIn(rule, management_style)
        self.assertIn(".management-buttons { grid-template-columns:minmax(0,1fr); }", text)
        self.assertIn(".management-buttons button:hover { background:#214d78;", text)
        self.assertIn("grid-template-columns:repeat(3,minmax(0,1fr))", text)
        self.assertIn('id="openSceneSettingsBtn"', text)
        self.assertIn('id="openRecipeManagerBtn"', text)
        self.assertIn('id="openRobotTransformBtn"', text)
        self.assertIn('class="recognition-fields"', text)
        self.assertIn(".recognition-action { display:grid; grid-template-rows:auto auto auto; align-content:start; gap:1px", text)
        self.assertIn(".replay-option { display:flex; align-items:center; gap:6px; margin:8px 0 4px; white-space:nowrap; }", text)
        self.assertIn(".replay-option input { width:auto; flex:0 0 auto; margin:0; }", text)
        self.assertNotIn(".recognition-action label { margin:0 0 6px; }", text)
        self.assertEqual(text.count('class="recognition-pair"'), 2)
        self.assertLess(text.index("选择完整配方"), text.index("最低匹配分"))
        self.assertLess(text.index("识别所用空场/ROI"), text.index("最小正反分差"))
        self.assertLess(text.index("最大识别数量"), text.index('id="detectBtn"'))
        self.assertIn('id="minScore" type="number" value="0.3"', text)
        self.assertIn('id="minMargin" type="number" value="0.005"', text)
        self.assertIn('id="recipeSelect" type="hidden"', text)
        self.assertIn('id="recipeSelectBtn" class="primary recipe-select-button"', text)
        self.assertIn('id="recipeSelectionModal" class="modal" hidden', text)
        self.assertIn('id="recipeChoiceGrid" class="recipe-choice-grid"', text)
        self.assertIn(".recipe-choice-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr));", text)
        self.assertIn(".recipe-choice-card { width:100%; min-height:288px;", text)
        self.assertIn('id="recipeSort" aria-label="配方排序方式"', text)
        self.assertIn('<option value="name_asc">首字母正序</option>', text)
        self.assertIn('<option value="name_desc">首字母逆序</option>', text)
        self.assertIn('<option value="updated_desc">更新时间从新到旧</option>', text)
        self.assertIn('<option value="updated_asc">更新时间从旧到新</option>', text)
        recipe_selection_modal = text[
            text.index('id="recipeSelectionModal"') : text.index('id="robotTransformModal"')
        ]
        self.assertLess(recipe_selection_modal.index('id="recipeSort"'), recipe_selection_modal.index('data-close-modal'))
        self.assertNotIn("status.textContent='可识别'", text)
        self.assertIn("nameA.localeCompare(nameB,'zh-CN'", text)
        self.assertIn("Date.parse(a.updated_at||'')", text)
        self.assertIn("appendRecipePreview(previews,recipe,'front')", text)
        self.assertIn("appendRecipePreview(previews,recipe,'back')", text)
        self.assertIn("preview_urls||{})[side]", text)
        self.assertIn("card.className=`recipe-choice-card", text)
        self.assertIn('id="robotTransformModal" class="modal" hidden', text)
        robot_modal = text[text.index('id="robotTransformModal"'):text.index('id="busy"')]
        self.assertLess(robot_modal.index("旋转 / °"), robot_modal.index("平移 / mm"))
        self.assertIn('id="robotSimMode"', robot_modal)
        self.assertIn('id="robotTransformCanvas" width="640" height="360"', robot_modal)
        self.assertIn("机械臂固定在网格：X 向右、Y 向前、Z 向上", robot_modal)
        self.assertIn("相机默认在上方：X 向右、Y 向后、Z 向下", robot_modal)
        self.assertIn("相机坐标系位姿仿真预览", robot_modal)
        self.assertIn("相机轴上左键：编辑位姿；空白处左键：旋转视角", robot_modal)
        self.assertIn("function robotViewRotatePoint(point)", text)
        self.assertIn("function robotProjectedDelta(point,scale=robotSimScale)", text)
        self.assertIn("width*.5+robotSimViewX+delta[0]", text)
        self.assertIn("viewAnchorY+robotSimViewY+delta[1]", text)
        self.assertIn("cameraOrigin=[pose.tx,pose.ty,pose.tz],robotOrigin=[0,0,0]", text)
        self.assertIn("frame(robotOrigin,[[1,0,0],[0,1,0],[0,0,1]],'机械臂基坐标系原点'", text)
        self.assertIn("frame(cameraOrigin,robotRotationBasis(pose),'相机坐标系原点'", text)
        self.assertIn("实线为正轴，虚线为负轴；⊙ 朝屏幕外，⊗ 朝屏幕内", robot_modal)
        self.assertIn("function robotBasisHandedness(basis)", text)
        self.assertIn("function robotVectorCross(a,b)", text)
        self.assertIn("function robotViewBasisFromYawPitch(yaw,pitch)", text)
        self.assertIn("function robotRotateViewBasis(basis,axis,angle)", text)
        self.assertIn("function depthAxisMarker(center,color,label,towardViewer,lineWidth,alpha)", text)
        self.assertIn("function planarAxis(start,end,color,label,lineWidth,negative,alpha)", text)
        self.assertIn("if(screenLength<4)", text)
        self.assertIn("viewDepth>0,lineWidth,alpha", text)
        self.assertIn("viewDepth<0,lineWidth,alpha*.52", text)
        self.assertIn("`-${labels[index]}`", text)
        self.assertIn("endpoints.push(positiveEnd,negativeEnd)", text)
        self.assertIn("rightHanded=robotBasisHandedness(basis)>0", text)
        self.assertNotIn("机械臂（固定）", robot_modal)
        self.assertNotIn("相机（可调）", robot_modal)
        self.assertIn("function applyRobotSimulationViewPreset()", text)
        self.assertIn("function robotNiceGridStep(value)", text)
        self.assertIn("screenRadius=Math.hypot(width,height)+2*Math.hypot(robotSimViewX,robotSimViewY)", text)
        self.assertIn("gridExtent/45", text)
        self.assertIn("gridStart=Math.floor(-gridExtent/gridStep)*gridStep", text)
        self.assertIn("gridEnd=Math.ceil(gridExtent/gridStep)*gridStep", text)
        self.assertNotIn("for(let value=-extent;value<=extent", text)
        self.assertIn("translate_xy:{right:[0,-1,0],up:[1,0,0],out:[0,0,1]}", text)
        self.assertIn("translate_z:{right:[1,0,0],up:[0,0,1],out:[0,-1,0]}", text)
        self.assertIn("function robotRotationViewPreset(mode,cameraBasis)", text)
        self.assertIn("rotate_rx:[1,2,0],rotate_ry:[2,0,1],rotate_rz:[0,1,2]", text)
        self.assertIn("preset=robotRotationViewPreset(mode,cameraBasis)||translationPresets[mode]", text)
        self.assertIn("robotVectorDot(cameraBasis[axisIndex],preset.out)<.999", text)
        self.assertIn("rotationView=$('robotSimMode').value.startsWith('rotate_')", text)
        self.assertIn("viewFocus=rotationView?cameraOrigin:robotOrigin", text)
        self.assertIn("viewAnchorY=rotationView?height*.5:height*.74", text)
        self.assertIn("point[0]-viewFocus[0]", text)
        self.assertIn("robotBasisHandedness([preset.right,preset.up,preset.out])<.999", text)
        self.assertIn("robotSimViewBasis=robotCloneViewBasis(preset)", text)
        self.assertIn("robotSimViewX=0;robotSimViewY=0;drawRobotSimulation()", text)
        self.assertIn("$('robotSimMode').addEventListener('change',applyRobotSimulationViewPreset)", text)
        self.assertIn("function resetRobotSimulationDefaultView()", text)
        self.assertIn("ROBOT_SIM_DEFAULT_VIEW = robotViewBasisFromYawPitch(-0.55,0.55)", text)
        self.assertIn("robotSimZoom=1;drawRobotSimulation()", text)
        self.assertIn("requestAnimationFrame(resetRobotSimulationDefaultView)", text)
        self.assertNotIn("requestAnimationFrame(drawRobotSimulation)", text)
        self.assertNotIn("requestAnimationFrame(applyRobotSimulationViewPreset)", text)
        self.assertIn("robotTransformCanvas.addEventListener('pointermove'", text)
        self.assertIn("setRobotFormValue('robotTx'", text)
        self.assertIn("setRobotFormValue('robotTz'", text)
        self.assertIn("robotSimScale = 0.6, robotSimZoom = 1", text)
        self.assertIn("event.button!==0&&event.button!==1", text)
        self.assertIn("function robotCameraHitTest(point)", text)
        self.assertIn("robotCameraHitTest(point)?'pose':'orbit'", text)
        self.assertIn("if(robotSimDrag.kind==='view')", text)
        self.assertIn("if(robotSimDrag.kind==='orbit')", text)
        self.assertIn("const yawed=robotRotateViewBasis(robotSimDrag.viewBasis,[0,0,1],-dx*.006)", text)
        self.assertIn("robotRotateViewBasis(yawed,yawed.right,-dy*.006)", text)
        self.assertIn("robotSimViewX=robotSimDrag.viewX+dx", text)
        self.assertIn("projectionX:robotProjectedDelta([1,0,0])", text)
        self.assertIn("const deltaX=(dx*b[1]-b[0]*dy)/determinant", text)
        self.assertIn("classList.remove('dragging','panning','orbiting')", text)
        self.assertIn("robotSimZoom=Math.max(.3,Math.min(4,robotSimZoom*factor))", text)
        self.assertIn("robotTransformCanvas.addEventListener('wheel'", text)
        self.assertIn("缩放 ${Math.round(robotSimZoom*100)}%", text)
        self.assertIn("['robotTx','robotTy','robotTz','robotRx','robotRy','robotRz'].forEach", text)
        self.assertIn("addEventListener('input',drawRobotSimulation)", text)
        self.assertIn('id="robotCoordinateResult" class="robot-coordinate-result" hidden', text)
        self.assertIn("排序第一物体（排序 1", text)
        self.assertIn("position_robot_mm", text)
        self.assertIn("'/api/robot-transform'", text)
        self.assertIn('id="sceneSettingsModal" class="modal" hidden', text)
        self.assertIn('id="recipeManagerModal" class="modal" hidden', text)
        self.assertIn('id="renameRecipeName"', text)
        self.assertIn('id="renameRecipeBtn"', text)
        self.assertIn("await api('/api/recipe/rename'", text)
        self.assertIn("$('openSceneSettingsBtn').onclick=()=>openModal('sceneSettingsModal')", text)
        self.assertIn("$('openRecipeManagerBtn').onclick=()=>openModal('recipeManagerModal')", text)
        self.assertIn("overflow-y:auto; overscroll-behavior:contain", text)
        self.assertNotIn('id="confirmRecipeBtn"', text)
        self.assertNotIn("工艺确认", text)
        self.assertNotIn("示教背景不限颜色和材质", text)
        self.assertNotIn("单相机只判断可见上表面", text)
        self.assertNotIn("缩略图包含现用和已删除样本", text)
        self.assertNotIn("推荐流程：放入单个零件并抓图", text)

    def test_max_results_accepts_integer_range_and_rejects_invalid_values(self):
        self.assertEqual(app_module.detection_max_results({}), 20)
        self.assertEqual(app_module.detection_max_results({"max_results": "20"}), 20)
        for value in (0, 21, 2.5, "abc", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                app_module.detection_max_results({"max_results": value})

    def test_recognition_defaults_are_relaxed(self):
        self.assertEqual(app_module.DEFAULT_SCENE["min_score"], 0.3)
        self.assertEqual(app_module.DEFAULT_SCENE["min_margin"], 0.005)
        self.assertEqual(
            app_module.DEFAULT_ROBOT_TRANSFORM["translation_mm"],
            {"x": 0.0, "y": 0.0, "z": 800.0},
        )
        self.assertEqual(
            app_module.DEFAULT_ROBOT_TRANSFORM["rotation_deg"],
            {"rx": 180.0, "ry": 0.0, "rz": 0.0},
        )

    def test_legacy_recipe_samples_receive_preview_urls_from_sample_files(self):
        recipe = {"recipe_id": "光点云", "sides": {}, "ready": True}
        samples = [
            {"side": "front", "sample_id": "000", "active": True},
            {"side": "back", "sample_id": "006", "active": True},
        ]
        with patch("app.list_recipes", return_value=[recipe]), patch(
            "app.list_recipe_samples", return_value=samples
        ):
            result = app_module.list_recipes_with_previews()
        self.assertEqual(
            result[0]["preview_urls"]["front"],
            "/api/recipe/%E5%85%89%E7%82%B9%E4%BA%91/sample/front/000/preview.jpg",
        )
        self.assertTrue(result[0]["preview_urls"]["back"].endswith("/back/006/preview.jpg"))

    def test_recipe_can_be_renamed_without_losing_its_files(self):
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory) / "recipes"
            source = recipes / "旧配方"
            source.mkdir(parents=True)
            (source / "recipe.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "recipe_id": "旧配方",
                        "display_name": "旧配方",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (source / "保留文件.bin").write_bytes(b"recipe-data")
            with patch.object(app_module, "RECIPES_ROOT", recipes):
                response = self.client.post(
                    "/api/recipe/rename",
                    json={"recipe_id": "旧配方", "new_recipe_id": "新配方"},
                )
                self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                target = recipes / "新配方"
                self.assertFalse(source.exists())
                self.assertEqual((target / "保留文件.bin").read_bytes(), b"recipe-data")
                manifest = json.loads((target / "recipe.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["recipe_id"], "新配方")
                self.assertEqual(manifest["display_name"], "新配方")
                self.assertIn("updated_at", manifest)
                self.assertEqual(response.get_json()["recipe"]["recipe_id"], "新配方")

                collision = recipes / "已存在"
                collision.mkdir()
                (collision / "recipe.json").write_text("{}", encoding="utf-8")
                rejected = self.client.post(
                    "/api/recipe/rename",
                    json={"recipe_id": "新配方", "new_recipe_id": "已存在"},
                )
                self.assertEqual(rejected.status_code, 400)
                self.assertIn("已存在", rejected.get_json()["error"])
                self.assertTrue(target.is_dir())

    def test_robot_transform_is_saved_validated_and_applied(self):
        payload = {
            "translation_mm": {"x": 100, "y": 200, "z": 300},
            "rotation_deg": {"rx": 0, "ry": 0, "rz": 90},
        }
        with tempfile.TemporaryDirectory() as directory, patch.object(
            app_module, "ROBOT_TRANSFORM_PATH", Path(directory) / "robot_coordinate.json"
        ):
            saved = self.client.post("/api/robot-transform", json=payload)
            self.assertEqual(saved.status_code, 200, saved.get_data(as_text=True))
            config = saved.get_json()["robot_transform"]
            self.assertTrue(config["configured"])
            self.assertEqual(config["rotation_order"], "Rz*Ry*Rx")
            transformed = app_module.transform_camera_position(
                {"x": 10, "y": 0, "z": 0}, config
            )
            self.assertAlmostEqual(transformed["x"], 100.0, places=3)
            self.assertAlmostEqual(transformed["y"], 210.0, places=3)
            self.assertAlmostEqual(transformed["z"], 300.0, places=3)
            result = app_module.apply_robot_coordinates(
                {"detections": [{"position_camera_mm": {"x": 10, "y": 0, "z": 0}}]}
            )
            self.assertEqual(result["detections"][0]["position_robot_mm"], transformed)
            rejected = self.client.post(
                "/api/robot-transform",
                json={**payload, "rotation_deg": {"rx": 361, "ry": 0, "rz": 0}},
            )
            self.assertEqual(rejected.status_code, 400)
            self.assertIn("超出允许范围", rejected.get_json()["error"])

    def test_detection_cache_separates_different_result_limits(self):
        common = ("配方", "capture", "scene", .58, .04)
        first = app_module._detection_cache_key(*common, max_results=10)
        second = app_module._detection_cache_key(*common, max_results=20)
        self.assertNotEqual(first, second)

    def test_capture_rejects_invalid_result_limit_before_using_camera(self):
        with patch("app.capture_rgbd") as capture:
            response = self.client.post("/api/capture", json={"max_results": 21})
        self.assertEqual(response.status_code, 400)
        self.assertIn("1～20", response.get_json()["error"])
        capture.assert_not_called()

    def test_status_contract(self):
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["ok"])
        self.assertIn("camera", body)
        self.assertIn("scene", body)
        self.assertIn("recipes", body)
        self.assertIn("scene_configs", body)
        self.assertIn("deleted_recipes", body)
        self.assertIn("robot_transform", body)
        self.assertIn("persistent_rgbd", body["camera"])
        self.assertIn("accelerated_segmentation", body)

    def test_capture_endpoint_reports_persistent_snapshot_latency(self):
        with patch(
            "app.capture_rgbd",
            return_value=("20260820_120000_000001", {"capture_mode": "aligned_rgbd_persistent"}),
        ):
            response = self.client.post("/api/capture", json={})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        self.assertEqual(body["capture_id"], "20260820_120000_000001")
        self.assertGreaterEqual(body["capture_ms"], 0.0)

    def test_capture_precompute_scheduler_submits_the_detection(self):
        completed = Future()
        completed.set_result({"ok": True})
        body = {
            "recipe_id": "光点云",
            "scene_config_id": "blue-bin",
            "min_score": 0.55,
            "min_margin": 0.025,
        }
        with patch(
            "app._detection_recipe_token", return_value=(("recipe.json", 1, 2),)
        ), patch(
            "app._detection_scene_token", return_value=("blue-bin", 1, 2, 3, 4)
        ), patch.object(
            app_module._DETECTION_EXECUTOR, "submit", return_value=completed
        ) as submit, patch.dict(
            app_module._DETECTION_CACHE, {}, clear=True
        ):
            scheduled = _schedule_detection(body, "capture-1")
        self.assertIs(scheduled, completed)
        submit.assert_called_once()

    def test_live_prepare_endpoint_is_non_blocking(self):
        with patch(
            "app._schedule_live_prepare",
            return_value={"busy": True, "ready": False, "scheduled": True},
        ):
            response = self.client.post(
                "/api/detect/live-prepare",
                json={"recipe_id": "光点云", "scene_config_id": "blue-bin"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["scheduled"])

    def test_live_detection_ignores_stale_capture_and_returns_fresh_frame_contract(self):
        result = {
            "ok": True,
            "capture_id": "fresh-capture",
            "timing_ms": {"capture": 0.0, "recognition": 1.0, "total": 1.0},
        }
        with patch("app.validate_recipe_id", return_value="配方"), patch(
            "app.capture_rgbd", return_value=("fresh-capture", {})
        ) as capture, patch(
            "app._detection_recipe_token", return_value=(("recipe.json", 1, 2),)
        ), patch(
            "app._detection_scene_token", return_value=("scene", 1, 2, 3, 4)
        ), patch(
            "app._run_detection_for_capture", return_value=result
        ) as run, patch.dict(
            app_module._DETECTION_CACHE, {}, clear=True
        ):
            response = self.client.post(
                "/api/detect",
                json={
                    "recipe_id": "配方",
                    "scene_config_id": "scene",
                    "capture_id": "stale-capture",
                    "frame_mode": "live_current",
                    "client_request_id": "web-1",
                },
            )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        capture.assert_called_once()
        self.assertEqual(run.call_args.args[1], "fresh-capture")
        self.assertEqual(body["capture_id"], "fresh-capture")
        self.assertEqual(body["frame_source"], "live_current")
        self.assertTrue(body["fresh_capture"])
        self.assertEqual(body["client_request_id"], "web-1")

    def test_frozen_detection_is_explicit_and_does_not_capture_live_frame(self):
        result = {
            "ok": True,
            "capture_id": "frozen-capture",
            "timing_ms": {"capture": 0.0, "recognition": 1.0, "total": 1.0},
        }
        with patch("app.validate_recipe_id", return_value="配方"), patch(
            "app.validate_capture"
        ) as validate, patch(
            "app.capture_rgbd"
        ) as capture, patch(
            "app._detection_recipe_token", return_value=(("recipe.json", 1, 2),)
        ), patch(
            "app._detection_scene_token", return_value=("scene", 1, 2, 3, 4)
        ), patch(
            "app._run_detection_for_capture", return_value=result
        ) as run, patch.dict(
            app_module._DETECTION_CACHE, {}, clear=True
        ):
            response = self.client.post(
                "/api/detect",
                json={
                    "recipe_id": "配方",
                    "scene_config_id": "scene",
                    "capture_id": "frozen-capture",
                    "frame_mode": "frozen_capture",
                },
            )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        validate.assert_called_once()
        capture.assert_not_called()
        self.assertEqual(run.call_args.args[1], "frozen-capture")
        self.assertEqual(body["frame_source"], "frozen_capture")
        self.assertFalse(body["fresh_capture"])

    def test_detection_response_is_strict_browser_json_when_diagnostics_are_infinite(self):
        result = {
            "ok": True,
            "capture_id": "frozen-capture",
            "timing_ms": {"capture": 0.0, "recognition": 1.0, "total": 1.0},
            "segmentation": {
                "tight_stack_base_quality": float("inf"),
                "unused_score": float("nan"),
            },
        }
        with patch("app.validate_recipe_id", return_value="配方"), patch(
            "app.validate_capture"
        ), patch(
            "app._detection_recipe_token", return_value=(("recipe.json", 1, 2),)
        ), patch(
            "app._detection_scene_token", return_value=("scene", 1, 2, 3, 4)
        ), patch(
            "app._run_detection_for_capture", return_value=result
        ), patch.dict(
            app_module._DETECTION_CACHE, {}, clear=True
        ):
            response = self.client.post(
                "/api/detect",
                json={
                    "recipe_id": "配方",
                    "scene_config_id": "scene",
                    "capture_id": "frozen-capture",
                    "frame_mode": "frozen_capture",
                },
            )
        raw = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200, raw)
        self.assertNotIn("Infinity", raw)
        self.assertNotIn("NaN", raw)
        strict = json.loads(
            raw,
            parse_constant=lambda value: self.fail(
                f"non-standard JSON constant leaked: {value}"
            ),
        )
        self.assertIsNone(strict["segmentation"]["tight_stack_base_quality"])
        self.assertIsNone(strict["segmentation"]["unused_score"])

    def test_json_safe_supports_numpy_values_and_strict_disk_serialization(self):
        safe = _json_safe(
            {
                "finite": np.float32(1.25),
                "invalid": np.float64(-np.inf),
                "integer": np.int32(7),
                "flag": np.bool_(True),
            }
        )
        encoded = json.dumps(safe, allow_nan=False)
        self.assertEqual(json.loads(encoded), {
            "finite": 1.25,
            "invalid": None,
            "integer": 7,
            "flag": True,
        })

    @staticmethod
    def _stable_gate_fixture():
        height, width = 160, 220
        color = np.full((height, width, 3), 35, np.uint8)
        depth = np.full((height, width), 1000, np.uint16)
        background = depth.copy()
        roi = np.full((height, width), 255, np.uint8)
        x0, y0, x1, y1 = 58, 48, 162, 112
        cv2.rectangle(color, (x0, y0), (x1, y1), (90, 120, 155), -1)
        cv2.rectangle(color, (x0 + 9, y0 + 9), (109, y1 - 9), (55, 75, 95), -1)
        cv2.rectangle(color, (110, y0 + 9), (x1 - 9, y1 - 9), (145, 165, 185), -1)
        cv2.rectangle(depth, (x0, y0), (x1, y1), 960, -1)
        contour = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        previous = {
            "color": color.copy(),
            "depth": depth.copy(),
            "result": {"detections": [{"contour": contour}]},
        }
        return previous, color, depth, roi, background

    def test_stable_scene_gate_accepts_same_scene_sensor_variation(self):
        previous, color, depth, roi, background = self._stable_gate_fixture()
        current_color = np.clip(color.astype(np.int16) + 1, 0, 255).astype(np.uint8)
        current_depth = depth.copy()
        current_depth[current_depth == 960] += 1
        metrics = _stable_scene_metrics(
            previous, current_color, current_depth, roi, background, 4.0, 250.0
        )
        self.assertTrue(metrics["passed"], metrics)

    def test_stable_scene_gate_rejects_part_motion(self):
        previous, color, depth, roi, background = self._stable_gate_fixture()
        matrix = np.float32([[1, 0, 10], [0, 1, 0]])
        moved_color = cv2.warpAffine(
            color, matrix, (color.shape[1], color.shape[0]), borderValue=(35, 35, 35)
        )
        moved_depth = cv2.warpAffine(
            depth,
            matrix,
            (depth.shape[1], depth.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderValue=1000,
        )
        metrics = _stable_scene_metrics(
            previous, moved_color, moved_depth, roi, background, 4.0, 250.0
        )
        self.assertFalse(metrics["passed"], metrics)

    def test_stable_scene_gate_rejects_added_part(self):
        previous, color, depth, roi, background = self._stable_gate_fixture()
        changed_color, changed_depth = color.copy(), depth.copy()
        cv2.rectangle(changed_color, (8, 55), (45, 105), (90, 120, 155), -1)
        cv2.rectangle(changed_depth, (8, 55), (45, 105), 960, -1)
        metrics = _stable_scene_metrics(
            previous, changed_color, changed_depth, roi, background, 4.0, 250.0
        )
        self.assertFalse(metrics["passed"], metrics)

    def test_stable_scene_gate_rejects_surface_flip(self):
        previous, color, depth, roi, background = self._stable_gate_fixture()
        changed_color = color.copy()
        interior = changed_color[57:104, 67:154]
        changed_color[57:104, 67:154] = cv2.flip(interior, 1)
        metrics = _stable_scene_metrics(
            previous, changed_color, depth, roi, background, 4.0, 250.0
        )
        self.assertFalse(metrics["passed"], metrics)

    def test_stable_scene_gate_rejects_surface_depth_change(self):
        previous, color, depth, roi, background = self._stable_gate_fixture()
        changed_depth = depth.copy()
        changed_depth[55:106, 65:155] -= 6
        metrics = _stable_scene_metrics(
            previous, color, changed_depth, roi, background, 4.0, 250.0
        )
        self.assertFalse(metrics["passed"], metrics)

    def test_stable_reference_pool_retains_full_result_anchor(self):
        key = ("recipe", "scene")
        shape = (12, 16)
        anchor_color = np.full((*shape, 3), 10, np.uint8)
        anchor_depth = np.full(shape, 900, np.uint16)
        anchor_result = {"detections": [{"contour": [[1, 1], [8, 1], [8, 8]]}]}
        with patch.dict(app_module._STABLE_RESULTS, {}, clear=True):
            app_module._remember_authoritative_stable_result(
                key, anchor_color, anchor_depth, anchor_result
            )
            generation = app_module._STABLE_RESULTS[key]["generation"]
            for value in range(app_module._STABLE_RECENT_REFERENCE_LIMIT + 2):
                self.assertTrue(
                    app_module._remember_verified_stable_frame(
                        key,
                        np.full((*shape, 3), 20 + value, np.uint8),
                        np.full(shape, 901 + value, np.uint16),
                        anchor_result,
                        expected_generation=generation,
                    )
                )
            entry = app_module._STABLE_RESULTS[key]
            candidates = app_module._stable_reference_candidates(entry)
            self.assertEqual(len(entry["recent"]), app_module._STABLE_RECENT_REFERENCE_LIMIT)
            self.assertTrue(np.array_equal(candidates[-1]["color"], anchor_color))
            self.assertEqual(int(candidates[0]["depth"][0, 0]), 902 + app_module._STABLE_RECENT_REFERENCE_LIMIT)

    def test_stale_verified_frame_cannot_cross_new_full_result(self):
        key = ("recipe", "scene")
        color = np.zeros((10, 10, 3), np.uint8)
        depth = np.full((10, 10), 900, np.uint16)
        result = {"detections": []}
        with patch.dict(app_module._STABLE_RESULTS, {}, clear=True):
            app_module._remember_authoritative_stable_result(key, color, depth, result)
            stale_generation = app_module._STABLE_RESULTS[key]["generation"]
            newer_color = np.full_like(color, 80)
            app_module._remember_authoritative_stable_result(
                key, newer_color, depth, result
            )
            appended = app_module._remember_verified_stable_frame(
                key,
                np.full_like(color, 20),
                depth,
                result,
                expected_generation=stale_generation,
            )
            self.assertFalse(appended)
            entry = app_module._STABLE_RESULTS[key]
            self.assertEqual(entry["recent"], [])
            self.assertTrue(np.array_equal(entry["anchor"]["color"], newer_color))

    def test_stable_reuse_source_allows_supported_contours_with_rejections(self):
        result = {
            "detections": [
                {"accepted": True, "orientation_best_effort": False},
                {"accepted": False, "orientation_best_effort": False},
            ],
            "segmentation": {
                "partial_dense_outline_fit_diagnostics": [
                    {
                        "applied": True,
                        "complete_outline_preserved": True,
                        "owned_source_edge_support_ratio": 0.95,
                        "input_coverage_ratio": 0.82,
                        "target_area_ratio": 0.91,
                    },
                    {
                        "applied": True,
                        "complete_outline_preserved": True,
                        "owned_source_edge_support_ratio": 0.88,
                        "input_coverage_ratio": 0.74,
                        "target_area_ratio": 0.85,
                    },
                ]
            },
        }
        self.assertTrue(_result_reliable_for_stable_reuse(result))

    def test_stable_reuse_source_rejects_unsupported_contour(self):
        result = {
            "detections": [
                {"accepted": False, "orientation_best_effort": False}
            ],
            "segmentation": {
                "partial_dense_outline_fit_diagnostics": [
                    {
                        "applied": True,
                        "complete_outline_preserved": True,
                        "owned_source_edge_support_ratio": 0.71,
                        "input_coverage_ratio": 0.95,
                        "target_area_ratio": 1.0,
                    }
                ]
            },
        }
        self.assertFalse(_result_reliable_for_stable_reuse(result))

    def test_stable_reuse_source_rejects_high_score_without_contour_evidence(self):
        result = {
            "detections": [
                {
                    "accepted": True,
                    "score": 0.99,
                    "orientation_best_effort": False,
                }
            ],
            "segmentation": {},
        }
        self.assertFalse(_result_reliable_for_stable_reuse(result))

    def test_named_scene_configs_can_be_saved_selected_and_deleted(self):
        color = np.full((60, 80, 3), 100, np.uint8)
        depth = np.full((60, 80), 800, np.uint16)
        xyz = np.zeros((60, 80, 3), np.float32)
        roi = [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.multiple(
                "app",
                DATA_ROOT=root,
                SCENE_PATH=root / "scene.json",
                BACKGROUND_PATH=root / "background_depth.npy",
                SCENE_CONFIGS_ROOT=root / "scene_configs",
                SCENE_TRASH_ROOT=root / ".trash" / "scene_configs",
                RECIPE_TRASH_ROOT=root / ".trash" / "recipes",
            ), patch("app.load_capture", return_value=(color, depth, xyz, {})):
                missing_name = self.client.post(
                    "/api/scene/background",
                    json={"capture_id": "empty", "roi_normalized": roi},
                )
                self.assertEqual(missing_name.status_code, 400)
                first = self.client.post(
                    "/api/scene/background",
                    json={"name": "蓝框", "capture_id": "empty-1", "roi_normalized": roi},
                )
                self.assertEqual(first.status_code, 200, first.get_data(as_text=True))
                first_id = first.get_json()["scene"]["active_config_id"]
                second = self.client.post(
                    "/api/scene/background",
                    json={"name": "备用框", "capture_id": "empty-2", "roi_normalized": roi},
                )
                second_id = second.get_json()["scene"]["active_config_id"]
                self.assertNotEqual(first_id, second_id)
                activated = self.client.post(
                    "/api/scene/config/activate", json={"config_id": first_id}
                )
                self.assertEqual(activated.get_json()["scene"]["active_config_name"], "蓝框")
                deleted = self.client.delete(f"/api/scene/config/{second_id}")
                self.assertEqual(deleted.status_code, 200)
                self.assertEqual(len(deleted.get_json()["scene_configs"]), 1)

    def test_low_depth_ratio_scene_is_saved_with_visible_warning(self):
        color = np.full((100, 100, 3), 100, np.uint8)
        depth = np.zeros((100, 100), np.uint16)
        depth[:, :40] = 800
        xyz = np.zeros((100, 100, 3), np.float32)
        roi = [[0.01, 0.01], [0.99, 0.01], [0.99, 0.99], [0.01, 0.99]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.multiple(
                "app",
                DATA_ROOT=root,
                SCENE_PATH=root / "scene.json",
                BACKGROUND_PATH=root / "background_depth.npy",
                SCENE_CONFIGS_ROOT=root / "scene_configs",
                SCENE_TRASH_ROOT=root / ".trash" / "scene_configs",
                RECIPE_TRASH_ROOT=root / ".trash" / "recipes",
            ), patch("app.load_capture", return_value=(color, depth, xyz, {})):
                response = self.client.post(
                    "/api/scene/background",
                    json={"name": "低有效率框", "capture_id": "empty", "roi_normalized": roi},
                )
                self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                body = response.get_json()
                self.assertIsNotNone(body["warning"])
                self.assertEqual(body["saved_config"]["display_name"], "低有效率框")
                self.assertEqual(len(body["scene_configs"]), 1)

    def test_recipe_delete_is_recoverable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipes = root / "recipes"
            trash = root / ".trash" / "recipes"
            target = recipes / "可恢复配方"
            target.mkdir(parents=True)
            (target / "recipe.json").write_text(
                json.dumps({"recipe_id": "可恢复配方", "display_name": "可恢复配方"}),
                encoding="utf-8",
            )
            trash.mkdir(parents=True)
            with patch.multiple("app", RECIPES_ROOT=recipes, RECIPE_TRASH_ROOT=trash):
                deleted = self.client.delete(
                    "/api/recipe/可恢复配方",
                    json={"confirmation_text": "可恢复配方"},
                )
                self.assertEqual(deleted.status_code, 200, deleted.get_data(as_text=True))
                trash_id = deleted.get_json()["deleted_recipes"][0]["trash_id"]
                self.assertFalse(target.exists())
                restored = self.client.post("/api/recipe/restore", json={"trash_id": trash_id})
                self.assertEqual(restored.status_code, 200, restored.get_data(as_text=True))
                self.assertTrue(target.is_dir())

    def test_invalid_recipe_is_rejected(self):
        response = self.client.post(
            "/api/recipe/configure",
            json={"recipe_id": "../escape", "symmetry_order": 1},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error_type"], "input")

    def test_arbitrary_background_mask_preview_contract(self):
        height, width = 180, 240
        yy, xx = np.indices((height, width))
        color = np.empty((height, width, 3), np.uint8)
        color[:, :, 0] = 20 + (xx % 31)
        color[:, :, 1] = 40 + (yy % 37)
        color[:, :, 2] = 60 + ((xx + yy) % 41)
        depth = np.full((height, width), 820, np.uint16)
        cv2.ellipse(color, (120, 90), (48, 28), 0, 0, 360, (138, 148, 153), -1)
        cv2.ellipse(depth, (120, 90), (48, 28), 0, 0, 360, 790, -1)
        xyz = np.zeros((height, width, 3), np.float32)
        polygon = [[0.20, 0.20], [0.80, 0.20], [0.80, 0.80], [0.20, 0.80]]
        with patch("app.load_capture", return_value=(color, depth, xyz, {})):
            response = self.client.post(
                "/api/recipe/mask-preview",
                json={"capture_id": "test", "polygon_normalized": polygon},
            )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["segmentation"]["segmentation_mode"], "rgbd_local_surface_auto")
        self.assertGreater(len(body["contour_normalized"]), 4)

    def test_recipe_confirmation_requires_explicit_confirmation_text(self):
        response = self.client.post(
            "/api/recipe/confirm",
            json={
                "recipe_id": "宽型刹车片_现场临时",
                "front_definition": "摩擦材料面",
                "back_definition": "标记背板面",
                "zero_definition": "工艺基准方向",
                "confirmation_text": "",
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("输入：确认", response.get_json()["error"])

    def test_background_calibration_is_not_applied_backwards_in_time(self):
        background_id = "20260814_114942_329647"
        self.assertTrue(background_is_compatible_capture(background_id, background_id))
        self.assertTrue(
            background_is_compatible_capture("20260814_120000_000001", background_id)
        )
        self.assertFalse(
            background_is_compatible_capture("20260812_095740_598335", background_id)
        )
        self.assertFalse(
            background_is_compatible_capture("legacy-20260811_154445_112898", background_id)
        )
        self.assertFalse(background_is_compatible_capture("import-arbitrary", background_id))

    def test_historical_replay_does_not_inherit_mutable_scene_height_range(self):
        recipe = {"manifest": {}}
        scene = {"min_height_mm": 18.0, "max_height_mm": 40.0}
        self.assertEqual(
            detection_height_range(
                recipe, scene, "adaptive_historical_or_unversioned"
            ),
            (5.0, 250.0),
        )
        self.assertEqual(
            detection_height_range(recipe, scene, "scene_background"),
            (18.0, 40.0),
        )
        recipe["manifest"].update({"min_height_mm": 7.0, "max_height_mm": 90.0})
        self.assertEqual(
            detection_height_range(
                recipe, scene, "adaptive_historical_or_unversioned"
            ),
            (7.0, 90.0),
        )


if __name__ == "__main__":
    unittest.main()
