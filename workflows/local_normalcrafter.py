# /// script
# dependencies = []
# 
# [tool.griptape-nodes]
# name = "Local_NormalCrafter"
# schema_version = "0.21.0"
# engine_version_created_with = "0.115.0"
# node_libraries_referenced = [["Griptape Nodes Library", "0.92.0"], ["kierans_vibe_library", "0.1.0"]]
# node_types_used = [["Griptape Nodes Library", "EndFlow"], ["Griptape Nodes Library", "StartFlow"], ["kierans_vibe_library", "NormalCrafterLocalNode"]]
# is_griptape_provided = false
# is_template = true
# is_internal = false
# creation_date = 2026-12-04T15:29:04.540261Z
# last_modified_date = 2026-12-04T15:38:07.337429Z
# workflow_shape = "{\"inputs\":{\"Start Flow\":{\"exec_out\":{\"name\":\"exec_out\",\"tooltip\":\"Connection to the next node in the execution chain\",\"type\":\"parametercontroltype\",\"input_types\":[\"parametercontroltype\"],\"output_type\":\"parametercontroltype\",\"default_value\":null,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":false,\"mode_allowed_property\":false,\"mode_allowed_output\":true,\"ui_options\":{\"parameter_render_location\":\"top\",\"display_name\":\"Flow Out\"},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":null,\"parent_element_name\":null},\"rgb\":{\"name\":\"rgb\",\"tooltip\":\"hello\",\"type\":\"VideoUrlArtifact\",\"input_types\":[\"VideoArtifact\",\"VideoUrlArtifact\"],\"output_type\":\"VideoUrlArtifact\",\"default_value\":\"\",\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true,\"hide\":false,\"tooltip\":\"hello\",\"step\":1},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"max_res\":{\"name\":\"max_res\",\"tooltip\":\"New parameter\",\"type\":\"int\",\"input_types\":[\"int\"],\"output_type\":\"int\",\"default_value\":1024,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"slider\":{\"min_val\":256,\"max_val\":1920},\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"process_length\":{\"name\":\"process_length\",\"tooltip\":\"New parameter\",\"type\":\"int\",\"input_types\":[\"int\"],\"output_type\":\"int\",\"default_value\":-1,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"target_fps\":{\"name\":\"target_fps\",\"tooltip\":\"New parameter\",\"type\":\"int\",\"input_types\":[\"int\"],\"output_type\":\"int\",\"default_value\":-1,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"window_size\":{\"name\":\"window_size\",\"tooltip\":\"New parameter\",\"type\":\"int\",\"input_types\":[\"int\"],\"output_type\":\"int\",\"default_value\":14,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"time_step_size\":{\"name\":\"time_step_size\",\"tooltip\":\"New parameter\",\"type\":\"int\",\"input_types\":[\"int\"],\"output_type\":\"int\",\"default_value\":10,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"decode_chunk_size\":{\"name\":\"decode_chunk_size\",\"tooltip\":\"New parameter\",\"type\":\"int\",\"input_types\":[\"int\"],\"output_type\":\"int\",\"default_value\":7,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"seed\":{\"name\":\"seed\",\"tooltip\":\"New parameter\",\"type\":\"int\",\"input_types\":[\"int\"],\"output_type\":\"int\",\"default_value\":42,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"cpu_offload\":{\"name\":\"cpu_offload\",\"tooltip\":\"New parameter\",\"type\":\"str\",\"input_types\":[\"str\"],\"output_type\":\"str\",\"default_value\":\"model\",\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"simple_dropdown\":[\"model\",\"sequential\",\"none\"],\"show_search\":true,\"search_filter\":\"\",\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null}}},\"outputs\":{\"End Flow\":{\"exec_in\":{\"name\":\"exec_in\",\"tooltip\":\"Control path when the flow completed successfully\",\"type\":\"parametercontroltype\",\"input_types\":[\"parametercontroltype\"],\"output_type\":\"parametercontroltype\",\"default_value\":null,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":false,\"mode_allowed_output\":false,\"ui_options\":{\"parameter_render_location\":\"top\",\"display_name\":\"Succeeded\"},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":null,\"parent_element_name\":null},\"failed\":{\"name\":\"failed\",\"tooltip\":\"Control path when the flow failed\",\"type\":\"parametercontroltype\",\"input_types\":[\"parametercontroltype\"],\"output_type\":\"parametercontroltype\",\"default_value\":null,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":false,\"mode_allowed_output\":false,\"ui_options\":{\"parameter_render_location\":\"top\",\"display_name\":\"Failed\"},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":null,\"parent_element_name\":null},\"was_successful\":{\"name\":\"was_successful\",\"tooltip\":\"Indicates whether it completed without errors.\",\"type\":\"bool\",\"input_types\":[\"bool\"],\"output_type\":\"bool\",\"default_value\":false,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":false,\"mode_allowed_property\":true,\"mode_allowed_output\":false,\"ui_options\":{},\"settable\":false,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":null,\"parent_element_name\":\"Status\"},\"result_details\":{\"name\":\"result_details\",\"tooltip\":\"Details about the operation result\",\"type\":\"str\",\"input_types\":[\"str\"],\"output_type\":\"str\",\"default_value\":null,\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":false,\"mode_allowed_output\":false,\"ui_options\":{\"multiline\":true,\"placeholder_text\":\"Details about the completion or failure will be shown here.\"},\"settable\":false,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":null,\"parent_element_name\":\"Status\"},\"output_video\":{\"name\":\"output_video\",\"tooltip\":\"New parameter\",\"type\":\"VideoUrlArtifact\",\"input_types\":[\"VideoUrlArtifact\"],\"output_type\":\"VideoUrlArtifact\",\"default_value\":\"\",\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null},\"preprocessed_video\":{\"name\":\"preprocessed_video\",\"tooltip\":\"New parameter\",\"type\":\"VideoUrlArtifact\",\"input_types\":[\"VideoUrlArtifact\"],\"output_type\":\"VideoUrlArtifact\",\"default_value\":\"\",\"tooltip_as_input\":null,\"tooltip_as_property\":null,\"tooltip_as_output\":null,\"mode_allowed_input\":true,\"mode_allowed_property\":true,\"mode_allowed_output\":true,\"ui_options\":{\"is_custom\":true,\"is_user_added\":true},\"settable\":true,\"is_user_defined\":true,\"private\":false,\"parent_container_name\":\"\",\"parent_element_name\":null}}}}"
# 
# ///

import argparse
import asyncio
import json
import logging
from griptape_nodes.bootstrap.workflow_executors.local_workflow_executor import LocalWorkflowExecutor
from griptape_nodes.bootstrap.workflow_executors.workflow_executor import WorkflowExecutor
from griptape_nodes.node_library.library_registry import IconVariant, NodeDeprecationMetadata, NodeMetadata
from griptape_nodes.retained_mode.events.connection_events import CreateConnectionRequest
from griptape_nodes.retained_mode.events.flow_events import CreateFlowRequest
from griptape_nodes.retained_mode.events.library_events import RegisterLibraryFromFileRequest
from griptape_nodes.retained_mode.events.node_events import CreateNodeRequest
from griptape_nodes.retained_mode.events.parameter_events import AddParameterToNodeRequest, AlterParameterDetailsRequest, SetParameterValueRequest
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.serialization.values import decode_value
from typing import Any

async def build_workflow() -> None:
    await GriptapeNodes.ahandle_request(RegisterLibraryFromFileRequest(library_name='Griptape Nodes Library', perform_discovery_if_not_found=True))
    await GriptapeNodes.ahandle_request(RegisterLibraryFromFileRequest(library_name='kierans_vibe_library', perform_discovery_if_not_found=True))
    # Every unique parameter value, stored once and keyed by a hash of its content.
    # Values that aren't plain data carry a '$type' naming their class; decode_value rebuilds them.
    top_level_unique_values_dict = {'e39eef82f61b21e2e7f762fcc4307358': 1024, '1bad6b8cf97131fceab8543e81f77571': -1, '8527a891e224136950ff32ca212b45bc': 14, '4a44dc15364204a80fe80e9039455cc1': 10, '7902699be42c8a8e46fbbb4501726517': 7, '73475cb40a568e8da8a045ced110137e': 42, '18fb9fa0b971b807a1312d3702d18747': 'model', 'd6181c293cd0a5aea6835f99f1b93da4': 'Yanrui95/NormalCrafter', '9bdf451db7d27df6af53bd805991528e': 'stabilityai/stable-video-diffusion-img2vid-xt', 'fcbcf165908dd18a9e49f7ff27810176': False, '12ae32cb1ec02d01eda3581b127c1fee': ''}
    # Create the Flow, then do work within it as context.
    flow0_name = (await GriptapeNodes.ahandle_request(CreateFlowRequest(parent_flow_name=None, flow_name='ControlFlow_1', metadata={}))).flow_name
    with GriptapeNodes.ContextManager().flow(flow0_name):
        node0_name = (await GriptapeNodes.ahandle_request(CreateNodeRequest(node_type='NormalCrafterLocalNode', specific_library_name='kierans_vibe_library', node_name='NormalCrafter (Local)', metadata={'position': {'x': 1164.761472386367, 'y': 443.3333333333335}, 'tempId': 'placing-1796398196942-t6qdcp', 'library_node_metadata': {'category': 'Plate Prep', 'description': "Runs NormalCrafter locally in-process (vendored pipeline, no remote M1 server) and shows a live estimated-VRAM label based on the input video's resolution.", 'display_name': 'NormalCrafter (Local)', 'tags': None, 'icon': 'clapperboard', 'color': None, 'group': 'edit', 'deprecation': None, 'is_node_group': None, 'declarations': []}, 'library': 'kierans_vibe_library', 'node_type': 'NormalCrafterLocalNode', 'size': {'width': 600, 'height': 1364}, 'showaddparameter': False}, initial_setup=True))).node_name
        node1_name = (await GriptapeNodes.ahandle_request(CreateNodeRequest(node_type='StartFlow', specific_library_name='Griptape Nodes Library', node_name='Start Flow', metadata={'position': {'x': 310.9506753224001, 'y': 443.3333333333335}, 'tempId': 'placing-1796398206561-sib1g9', 'library_node_metadata': {'category': 'workflows', 'description': 'Define the start of a workflow and pass parameters into the flow', 'display_name': 'Start Flow', 'tags': ['workflow', 'execution'], 'icon': None, 'color': None, 'group': 'create', 'deprecation': None, 'is_node_group': None, 'declarations': []}, 'library': 'Griptape Nodes Library', 'node_type': 'StartFlow', 'showaddparameter': True, 'size': {'width': 600, 'height': 841}}, initial_setup=True))).node_name
        with GriptapeNodes.ContextManager().node(node1_name):
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='rgb', default_value='', tooltip='hello', type='VideoUrlArtifact', input_types=['VideoArtifact', 'VideoUrlArtifact'], output_type='VideoUrlArtifact', ui_options={'is_custom': True, 'is_user_added': True, 'hide': False, 'tooltip': 'hello', 'step': 1}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='max_res', default_value=1024, tooltip='New parameter', type='int', input_types=['int'], output_type='int', ui_options={'slider': {'min_val': 256, 'max_val': 1920}, 'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='process_length', default_value=-1, tooltip='New parameter', type='int', input_types=['int'], output_type='int', ui_options={'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='target_fps', default_value=-1, tooltip='New parameter', type='int', input_types=['int'], output_type='int', ui_options={'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='window_size', default_value=14, tooltip='New parameter', type='int', input_types=['int'], output_type='int', ui_options={'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='time_step_size', default_value=10, tooltip='New parameter', type='int', input_types=['int'], output_type='int', ui_options={'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='decode_chunk_size', default_value=7, tooltip='New parameter', type='int', input_types=['int'], output_type='int', ui_options={'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='seed', default_value=42, tooltip='New parameter', type='int', input_types=['int'], output_type='int', ui_options={'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='cpu_offload', default_value='model', tooltip='New parameter', type='str', input_types=['str'], output_type='str', ui_options={'simple_dropdown': ['model', 'sequential', 'none'], 'show_search': True, 'search_filter': '', 'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
        node2_name = (await GriptapeNodes.ahandle_request(CreateNodeRequest(node_type='EndFlow', specific_library_name='Griptape Nodes Library', node_name='End Flow', metadata={'position': {'x': 2318.187943635108, 'y': 556.3333333333335}, 'tempId': 'placing-1796398212949-lpguib', 'library_node_metadata': {'category': 'workflows', 'description': 'Define the end of a workflow and return parameters from the flow', 'display_name': 'End Flow', 'tags': ['workflow', 'execution'], 'icon': None, 'color': None, 'group': 'create', 'deprecation': None, 'is_node_group': None, 'declarations': []}, 'library': 'Griptape Nodes Library', 'node_type': 'EndFlow', 'showaddparameter': True, 'size': {'width': 600, 'height': 728}}, initial_setup=True))).node_name
        with GriptapeNodes.ContextManager().node(node2_name):
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='output_video', default_value='', tooltip='New parameter', type='VideoUrlArtifact', input_types=['VideoUrlArtifact'], output_type='VideoUrlArtifact', ui_options={'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
            await GriptapeNodes.ahandle_request(AddParameterToNodeRequest(parameter_name='preprocessed_video', default_value='', tooltip='New parameter', type='VideoUrlArtifact', input_types=['VideoUrlArtifact'], output_type='VideoUrlArtifact', ui_options={'is_custom': True, 'is_user_added': True}, parent_container_name='', traits=[], initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='rgb', target_node_name=node0_name, target_parameter_name='input_video', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node0_name, source_parameter_name='output_video', target_node_name=node2_name, target_parameter_name='output_video', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node0_name, source_parameter_name='preprocessed_video', target_node_name=node2_name, target_parameter_name='preprocessed_video', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='max_res', target_node_name=node0_name, target_parameter_name='max_res', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='process_length', target_node_name=node0_name, target_parameter_name='process_length', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='target_fps', target_node_name=node0_name, target_parameter_name='target_fps', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='window_size', target_node_name=node0_name, target_parameter_name='window_size', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='time_step_size', target_node_name=node0_name, target_parameter_name='time_step_size', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='decode_chunk_size', target_node_name=node0_name, target_parameter_name='decode_chunk_size', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='seed', target_node_name=node0_name, target_parameter_name='seed', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='cpu_offload', target_node_name=node0_name, target_parameter_name='cpu_offload', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node1_name, source_parameter_name='exec_out', target_node_name=node0_name, target_parameter_name='exec_in', initial_setup=True))
        await GriptapeNodes.ahandle_request(CreateConnectionRequest(source_node_name=node0_name, source_parameter_name='exec_out', target_node_name=node2_name, target_parameter_name='exec_in', initial_setup=True))
        with GriptapeNodes.ContextManager().node(node0_name):
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='max_res', node_name=node0_name, value=decode_value(top_level_unique_values_dict['e39eef82f61b21e2e7f762fcc4307358']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='process_length', node_name=node0_name, value=decode_value(top_level_unique_values_dict['1bad6b8cf97131fceab8543e81f77571']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='target_fps', node_name=node0_name, value=decode_value(top_level_unique_values_dict['1bad6b8cf97131fceab8543e81f77571']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='window_size', node_name=node0_name, value=decode_value(top_level_unique_values_dict['8527a891e224136950ff32ca212b45bc']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='time_step_size', node_name=node0_name, value=decode_value(top_level_unique_values_dict['4a44dc15364204a80fe80e9039455cc1']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='decode_chunk_size', node_name=node0_name, value=decode_value(top_level_unique_values_dict['7902699be42c8a8e46fbbb4501726517']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='seed', node_name=node0_name, value=decode_value(top_level_unique_values_dict['73475cb40a568e8da8a045ced110137e']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='cpu_offload', node_name=node0_name, value=decode_value(top_level_unique_values_dict['18fb9fa0b971b807a1312d3702d18747']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='unet_repo', node_name=node0_name, value=decode_value(top_level_unique_values_dict['d6181c293cd0a5aea6835f99f1b93da4']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='base_svd_repo', node_name=node0_name, value=decode_value(top_level_unique_values_dict['9bdf451db7d27df6af53bd805991528e']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='was_successful', node_name=node0_name, value=decode_value(top_level_unique_values_dict['fcbcf165908dd18a9e49f7ff27810176']), initial_setup=True, is_output=False))
        with GriptapeNodes.ContextManager().node(node1_name):
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='rgb', node_name=node1_name, value=decode_value(top_level_unique_values_dict['12ae32cb1ec02d01eda3581b127c1fee']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='max_res', node_name=node1_name, value=decode_value(top_level_unique_values_dict['e39eef82f61b21e2e7f762fcc4307358']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='process_length', node_name=node1_name, value=decode_value(top_level_unique_values_dict['1bad6b8cf97131fceab8543e81f77571']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='target_fps', node_name=node1_name, value=decode_value(top_level_unique_values_dict['1bad6b8cf97131fceab8543e81f77571']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='window_size', node_name=node1_name, value=decode_value(top_level_unique_values_dict['8527a891e224136950ff32ca212b45bc']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='time_step_size', node_name=node1_name, value=decode_value(top_level_unique_values_dict['4a44dc15364204a80fe80e9039455cc1']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='decode_chunk_size', node_name=node1_name, value=decode_value(top_level_unique_values_dict['7902699be42c8a8e46fbbb4501726517']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='seed', node_name=node1_name, value=decode_value(top_level_unique_values_dict['73475cb40a568e8da8a045ced110137e']), initial_setup=True, is_output=False))
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='cpu_offload', node_name=node1_name, value=decode_value(top_level_unique_values_dict['18fb9fa0b971b807a1312d3702d18747']), initial_setup=True, is_output=False))
        with GriptapeNodes.ContextManager().node(node2_name):
            await GriptapeNodes.ahandle_request(SetParameterValueRequest(parameter_name='was_successful', node_name=node2_name, value=decode_value(top_level_unique_values_dict['fcbcf165908dd18a9e49f7ff27810176']), initial_setup=True, is_output=False))

def execute_workflow(input: dict, *, workflow_executor: WorkflowExecutor | None=None, **kwargs: Any) -> dict | None:
    return asyncio.run(aexecute_workflow(input=input, workflow_executor=workflow_executor, **kwargs))

async def aexecute_workflow(input: dict, *, workflow_executor: WorkflowExecutor | None=None, **kwargs: Any) -> dict | None:
    if workflow_executor is None:
        workflow_executor = LocalWorkflowExecutor(skip_library_loading=True, workflows_to_register=[__file__], **kwargs)
    async with workflow_executor as executor:
        GriptapeNodes.ContextManager().push_workflow(file_path=__file__)
        await build_workflow()
        await executor.arun(flow_input=input, **kwargs)
    return executor.output

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    LocalWorkflowExecutor.add_cli_arguments(parser)
    parser.add_argument('--json-input', default=None, help='JSON string containing parameter values. Takes precedence over individual parameter arguments if provided.')
    parser.add_argument('--exec_out', dest='exec_out', default=None, help='Connection to the next node in the execution chain')
    parser.add_argument('--rgb', dest='rgb', default=None, help='hello')
    parser.add_argument('--max_res', dest='max_res', default=None, help='New parameter')
    parser.add_argument('--process_length', dest='process_length', default=None, help='New parameter')
    parser.add_argument('--target_fps', dest='target_fps', default=None, help='New parameter')
    parser.add_argument('--window_size', dest='window_size', default=None, help='New parameter')
    parser.add_argument('--time_step_size', dest='time_step_size', default=None, help='New parameter')
    parser.add_argument('--decode_chunk_size', dest='decode_chunk_size', default=None, help='New parameter')
    parser.add_argument('--seed', dest='seed', default=None, help='New parameter')
    parser.add_argument('--cpu_offload', dest='cpu_offload', default=None, help='New parameter')
    args = parser.parse_args()
    flow_input = {}
    if args.json_input is not None:
        flow_input = json.loads(args.json_input)
    if args.json_input is None:
        if 'Start Flow' not in flow_input:
            flow_input['Start Flow'] = {}
        if args.exec_out is not None:
            flow_input['Start Flow']['exec_out'] = args.exec_out
        if args.rgb is not None:
            flow_input['Start Flow']['rgb'] = args.rgb
        if args.max_res is not None:
            flow_input['Start Flow']['max_res'] = args.max_res
        if args.process_length is not None:
            flow_input['Start Flow']['process_length'] = args.process_length
        if args.target_fps is not None:
            flow_input['Start Flow']['target_fps'] = args.target_fps
        if args.window_size is not None:
            flow_input['Start Flow']['window_size'] = args.window_size
        if args.time_step_size is not None:
            flow_input['Start Flow']['time_step_size'] = args.time_step_size
        if args.decode_chunk_size is not None:
            flow_input['Start Flow']['decode_chunk_size'] = args.decode_chunk_size
        if args.seed is not None:
            flow_input['Start Flow']['seed'] = args.seed
        if args.cpu_offload is not None:
            flow_input['Start Flow']['cpu_offload'] = args.cpu_offload
    executor = LocalWorkflowExecutor.from_cli_args(args, skip_library_loading=True, workflows_to_register=[__file__])
    workflow_output = execute_workflow(input=flow_input, workflow_executor=executor)
    print(workflow_output)
