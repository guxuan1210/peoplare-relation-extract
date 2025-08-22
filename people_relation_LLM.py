#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人物关系提取（使用langextract新API）
- 修复了langextract导入错误
- 使用新的langextract API
"""

import os
import json
import argparse
import subprocess
import time
import re
from typing import List, Dict, Any, Set, Tuple
import pandas as pd
import gradio as gr
import langextract as lx
from openai import OpenAI
import plotly.graph_objects as go
import networkx as nx
import requests

# === Ollama模型管理 ===
def get_ollama_models() -> List[str]:
    """通过命令行获取本地Ollama可用模型列表"""
    try:
        result = subprocess.run(
            ["ollama", "list"], 
            capture_output=True, 
            text=True, 
            timeout=10
        )
        if result.returncode != 0:
            return ["gemma2:2b", "llama3.2:3b"]  # 默认模型
        
        models = []
        for line in result.stdout.strip().split('\n')[1:]:  # 跳过标题行
            if line.strip():
                model_name = line.split()[0]
                if ':' in model_name:
                    models.append(model_name)
        
        return models if models else ["gemma2:2b", "llama3.2:3b"]
    except Exception:
        return ["gemma2:2b", "llama3.2:3b"]

def test_ollama_connection() -> tuple[bool, str]:
    """测试Ollama服务连接"""
    try:
        ollama_host = "http://localhost:11434"
        response = requests.get(f"{ollama_host}/api/tags", timeout=5)
        if response.status_code == 200:
            return True, "Ollama服务连接正常"
        else:
            return False, f"Ollama服务响应错误: {response.status_code}"
    except Exception as e:
        return False, f"无法连接到Ollama服务: {str(e)}"

def create_openai_client() -> OpenAI:
    """创建OpenAI客户端（用于Ollama兼容接口）"""
    return OpenAI(
        api_key="ollama",  # 硬编码密钥
        base_url="http://localhost:11434/v1"
    )

def test_openai_connection() -> tuple[bool, str]:
    """测试OpenAI兼容接口连接"""
    try:
        client = create_openai_client()
        models = client.models.list()
        return True, f"连接成功，发现 {len(models.data)} 个模型"
    except Exception as e:
        return False, f"连接失败: {str(e)}"

def test_model_availability(model_id: str) -> tuple[bool, str]:
    """测试特定模型是否可用"""
    try:
        client = create_openai_client()
        # 尝试简单的聊天完成来测试模型
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=5,
            timeout=10
        )
        return True, f"模型 {model_id} 可用"
    except Exception as e:
        return False, f"模型 {model_id} 不可用: {str(e)}"

# === 关系类型和提示词 ===
RELATION_TYPES = [
    "spouse", "parent", "child", "sibling", "colleague", "cofounder",
    "mentor", "rival", "friend", "ally", "boss", "subordinate",
]

PROMPT = f"""
You are an information extraction system. Extract ALL person-to-person relationships in the passage.
For each relation, produce ONE extraction of class "person_relation" with the following attributes:

- person_a_name (string, required)
- person_a_role (string, optional)
- person_b_name (string, required)
- person_b_role (string, optional)
- relation_type (string, one of: {', '.join(RELATION_TYPES)})
- evidence_span (string, the minimal text span supporting the relation)
- confidence (float between 0 and 1, your calibrated confidence)

Guidelines:
- Only include relations explicitly stated or strongly implied by the text.
- Keep names exactly as they appear in the input.
- Use directionality where relevant (e.g., parent vs child, boss vs subordinate).
- If multiple relations apply for the same pair, return multiple extractions.
- If a role is not available, omit the field or use an empty string.

Return only structured extractions in JSON format.
"""

def build_examples() -> List[lx.data.ExampleData]:
    """构建示例数据"""
    examples: List[lx.data.ExampleData] = []

    ex1_text = (
        "Barack Obama is married to Michelle Obama. "
        "During his presidency, Obama worked closely with Joe Biden."
    )
    examples.append(
        lx.data.ExampleData(
            text=ex1_text,
            extractions=[
                lx.data.Extraction(
                    extraction_class="person_relation",
                    extraction_text="Barack Obama is married to Michelle Obama.",
                    attributes={
                        "person_a_name": "Barack Obama",
                        "person_a_role": "President",
                        "person_b_name": "Michelle Obama",
                        "person_b_role": "",
                        "relation_type": "spouse",
                        "evidence_span": "Barack Obama is married to Michelle Obama.",
                        "confidence": 0.98,
                    },
                ),
                lx.data.Extraction(
                    extraction_class="person_relation",
                    extraction_text="Obama worked closely with Joe Biden.",
                    attributes={
                        "person_a_name": "Barack Obama",
                        "person_a_role": "President",
                        "person_b_name": "Joe Biden",
                        "person_b_role": "Vice President",
                        "relation_type": "colleague",
                        "evidence_span": "worked closely with Joe Biden",
                        "confidence": 0.90,
                    },
                ),
            ],
        )
    )
    return examples

# === 模型配置与关系提取 ===
def build_model_config(model_id: str, temperature: float = 0.2) -> lx.factory.ModelConfig:
    """构建模型配置"""
    return lx.factory.ModelConfig(
        model_id=model_id,
        provider_kwargs={
            "model_url": "http://localhost:11434",
            "format_type": lx.data.FormatType.JSON,
            "temperature": temperature,
        },
    )

def extract_relations(
    text: str,
    model_id: str = "gemma2:2b",
    temperature: float = 0.2,
):
    """提取人物关系（使用新的langextract API）"""
    if not text or not text.strip():
        raise ValueError("输入文本为空")
    
    # 验证模型
    model_ok, model_msg = test_model_availability(model_id)
    if not model_ok:
        raise ValueError(model_msg)
    
    # 使用新的langextract API
    examples = build_examples()
    model_config = build_model_config(model_id=model_id, temperature=temperature)
    result = lx.extract(
        text_or_documents=text,
        prompt_description=PROMPT,
        examples=examples,
        config=model_config,  # 使用config参数而不是language_model_type
        use_schema_constraints=True,
    )
    return result

def extract_relations_with_custom_prompt(
    text: str,
    model_id: str = "gemma2:2b",
    temperature: float = 0.2,
    custom_prompt: str = None,
    example_text: str = None
):
    """使用自定义提示词提取人物关系"""
    if not text or not text.strip():
        raise ValueError("输入文本为空")
    
    # 验证模型
    model_ok, model_msg = test_model_availability(model_id)
    if not model_ok:
        raise ValueError(model_msg)
    
    # 使用自定义提示词，如果没有则使用默认的
    prompt_to_use = custom_prompt if custom_prompt and custom_prompt.strip() else PROMPT
    
    try:
        # 构建自定义示例（如果提供了示例文本）
        examples = build_examples()
        if example_text and example_text.strip():
            # 这里可以根据需要构建自定义示例
            pass
        
        # 使用新的langextract API
        model_config = build_model_config(model_id=model_id, temperature=temperature)
        result = lx.extract(
            text_or_documents=text,
            prompt_description=prompt_to_use,
            examples=examples,
            config=model_config,  # 使用config参数而不是单独的参数
            use_schema_constraints=True,
        )
        return result
    except Exception as e:
        # 降级处理
        print(f"langextract解析失败: {e}")
        print("尝试使用简化的提取方式...")
        return extract_relations_fallback(text, model_id, temperature)

def extract_relations_fallback(
    text: str,
    model_id: str = "gemma2:2b",
    temperature: float = 0.2,
):
    """降级的关系提取方法，直接调用Ollama API"""
    # 改进的提示词，强调证据提取
    simple_prompt = f"""
请从以下文本中提取人物关系，以JSON格式返回结果。

要求：
1. 只提取明确的人物关系
2. 必须包含支持该关系的原文证据片段
3. 返回格式：{{"relations": [{{"person_a": "人名A", "person_b": "人名B", "relation": "关系类型", "evidence": "支持该关系的原文片段", "confidence": 0.8}}]}}
4. 关系类型包括：{', '.join(RELATION_TYPES)}
5. evidence字段必须是原文中的确切文本片段

文本：
{text}

请返回JSON格式的结果，确保每个关系都包含evidence字段：
"""
    
    try:
        # 直接调用Ollama API
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_id,
                "prompt": simple_prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": 1000
                }
            },
            timeout=60
        )
        
        if response.status_code != 200:
            raise Exception(f"Ollama API调用失败: {response.status_code}")
        
        result_text = response.json().get("response", "")
        
        # 尝试解析JSON
        json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
        if json_match:
            json_str = json_match.group()
            try:
                parsed_result = json.loads(json_str)
                return create_langextract_result(parsed_result)
            except json.JSONDecodeError:
                pass
        
        # 如果JSON解析失败，返回空结果
        return create_empty_result()
        
    except Exception as e:
        print(f"降级提取也失败: {e}")
        return create_empty_result()

def extract_relations_multiple_times(
    text: str,
    model_id: str = "gemma2:2b",
    temperature: float = 0.2,
    custom_prompt: str = None,
    example_text: str = None,
    num_iterations: int = 3
):
    """多次提取关系并去重"""
    all_results = []
    iteration_details = []
    
    for i in range(num_iterations):
        try:
            print(f"正在进行第 {i+1}/{num_iterations} 次提取...")
            result = extract_relations_with_custom_prompt(
                text, model_id, temperature, custom_prompt, example_text
            )
            
            # 转换为DataFrame
            df = result_to_dataframe(result)
            all_results.append(df)
            
            # 记录本次提取的详情
            iteration_info = {
                'iteration': i + 1,
                'relations_count': len(df),
                'relations': df.to_dict('records') if not df.empty else []
            }
            iteration_details.append(iteration_info)
            
        except Exception as e:
            print(f"第 {i+1} 次提取失败: {e}")
            iteration_details.append({
                'iteration': i + 1,
                'relations_count': 0,
                'relations': [],
                'error': str(e)
            })
    
    # 合并所有结果
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        # 去重
        deduplicated_df = deduplicate_relations_df(combined_df)
    else:
        combined_df = pd.DataFrame()
        deduplicated_df = pd.DataFrame()
    
    return {
        'final_result': deduplicated_df,
        'iteration_details': iteration_details,
        'total_before_dedup': len(combined_df) if not combined_df.empty else 0,
        'total_after_dedup': len(deduplicated_df) if not deduplicated_df.empty else 0
    }

# === 数据处理工具 ===
def result_to_dataframe(result):
    """转换结果为DataFrame，包含中文列名和完整证据信息"""
    rows: List[Dict[str, Any]] = []
    for e in (result.extractions or []):
        attrs = e.attributes or {}
        rows.append({
            "人物A": attrs.get("person_a_name", ""),
            "角色A": attrs.get("person_a_role", ""),
            "关系类型": attrs.get("relation_type", ""),
            "人物B": attrs.get("person_b_name", ""),
            "角色B": attrs.get("person_b_role", ""),
            "证据文本": attrs.get("evidence_span", ""),
            "置信度": attrs.get("confidence", None),
            # 原始字段，用于网络图生成
            "person_a_name": attrs.get("person_a_name", ""),
            "person_a_role": attrs.get("person_a_role", ""),
            "person_b_name": attrs.get("person_b_name", ""),
            "person_b_role": attrs.get("person_b_role", ""),
            "evidence_span": attrs.get("evidence_span", ""),
        })
    
    df = pd.DataFrame(rows)
    
    # 确保证据文本列显示完整内容
    if not df.empty and "证据文本" in df.columns:
        pd.set_option('display.max_colwidth', None)
        df["证据文本"] = df["证据文本"].astype(str).str.strip()
    
    return df

def deduplicate_relations_df(df):
    """去除重复的关系"""
    if df.empty:
        return df
    
    # 创建用于去重的键
    df['dedup_key'] = df.apply(lambda row: create_relation_key(
        row.get('person_a_name', ''), 
        row.get('person_b_name', ''), 
        row.get('relation_type', '')
    ), axis=1)
    
    # 按置信度排序，保留置信度最高的
    df_sorted = df.sort_values('置信度', ascending=False)
    
    # 去重，保留第一个（置信度最高的）
    deduplicated = df_sorted.drop_duplicates(subset=['dedup_key'], keep='first')
    
    # 删除临时列
    deduplicated = deduplicated.drop('dedup_key', axis=1)
    
    return deduplicated.reset_index(drop=True)

def create_relation_key(person_a, person_b, relation_type):
    """创建关系的唯一键"""
    # 标准化人名（去除空格，转小写）
    person_a_norm = person_a.strip().lower()
    person_b_norm = person_b.strip().lower()
    relation_norm = relation_type.strip().lower()
    
    # 对于对称关系，确保顺序一致
    symmetric_relations = {'spouse', 'sibling', 'colleague', 'friend', 'ally', 'rival'}
    
    if relation_norm in symmetric_relations:
        # 对称关系：按字母顺序排列人名
        if person_a_norm > person_b_norm:
            person_a_norm, person_b_norm = person_b_norm, person_a_norm
    
    return f"{person_a_norm}|{relation_norm}|{person_b_norm}"

# === 可视化工具 ===
def create_network_graph(df):
    """根据关系数据创建网络图"""
    if df.empty:
        return None
    
    # 创建有向图
    G = nx.DiGraph()
    
    # 添加节点和边
    for _, row in df.iterrows():
        person_a = row['person_a_name']
        person_b = row['person_b_name']
        relation = row['关系类型']
        evidence = row['evidence_span']
        confidence = row.get('置信度', 0.8)
        
        # 添加节点（如果不存在）
        if not G.has_node(person_a):
            G.add_node(person_a, role=row.get('person_a_role', ''))
        if not G.has_node(person_b):
            G.add_node(person_b, role=row.get('person_b_role', ''))
        
        # 添加边
        G.add_edge(person_a, person_b, 
                  relation=relation, 
                  evidence=evidence, 
                  confidence=confidence,
                  weight=confidence)
    
    return G

def plot_network_graph(G):
    """使用plotly绘制美化的交互式网络图"""
    if G is None or len(G.nodes()) == 0:
        return go.Figure().add_annotation(
            text="没有数据可显示",
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font_size=20
        )
    
    # 使用更好的布局算法
    pos = nx.spring_layout(G, k=2, iterations=100, seed=42)
    
    # 准备边的数据和标签
    edge_x = []
    edge_y = []
    edge_labels_x = []
    edge_labels_y = []
    edge_labels_text = []
    edge_colors = []
    
    # 定义关系类型颜色映射
    relation_colors = {
        'spouse': '#4ECDC4', 
        'parent': '#FF6B6B',
        'child': '#FF6B6B',
        'sibling': '#45B7D1',
        'colleague': '#DDA0DD',
        'cofounder': '#98D8C8',
        'mentor': '#96CEB4',
        'rival': '#E74C3C',
        'friend': '#FFEAA7',
        'ally': '#2ECC71',
        'boss': '#3498DB',
        'subordinate': '#3498DB',
        '其他': '#AED6F1'
    }
    
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        
        # 计算边的中点用于放置标签
        mid_x = (x0 + x1) / 2
        mid_y = (y0 + y1) / 2
        edge_labels_x.append(mid_x)
        edge_labels_y.append(mid_y)
        
        # 边的信息
        edge_data = G.edges[edge]
        relation = edge_data.get('relation', '其他')
        confidence = edge_data.get('confidence', 0)
        
        # 关系标签
        edge_labels_text.append(f"{relation}")
        
        # 根据关系类型设置颜色
        color = relation_colors.get(relation, relation_colors['其他'])
        edge_colors.extend([color, color, color])
    
    # 创建边的轨迹
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=3, color='rgba(136,136,136,0.8)'),
        hoverinfo='none',
        mode='lines'
    )
    
    # 创建边标签轨迹
    edge_labels_trace = go.Scatter(
        x=edge_labels_x, y=edge_labels_y,
        mode='text',
        text=edge_labels_text,
        textfont=dict(size=12, color='black'),
        textposition="middle center",
        hoverinfo='none',
        showlegend=False
    )
    
    # 准备节点数据
    node_x = []
    node_y = []
    node_text = []
    node_info = []
    node_colors = []
    node_sizes = []
    
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        # 节点信息
        node_data = G.nodes[node]
        role = node_data.get('role', '')
        degree = G.degree(node)
        
        node_text.append(node)
        node_info.append(f"<b>{node}</b><br>角色: {role}<br>关系数: {degree}")
        
        # 根据连接数设置大小和颜色
        node_sizes.append(max(40, degree * 15))  # 最小40，根据连接数增大
        node_colors.append(degree)
    
    # 创建节点轨迹
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        hoverinfo='text',
        text=node_text,
        textposition="middle center",
        textfont=dict(size=14, color='white', family='Arial Black'),
        hovertext=node_info,
        marker=dict(
            showscale=True,
            colorscale='Plasma',
            reversescale=False,
            color=node_colors,
            size=node_sizes,
            colorbar=dict(
                thickness=20,
                len=0.6,
                x=1.02,
                title=dict(
                    text="关系数量",
                    font=dict(size=14)
                )
            ),
            line=dict(width=3, color='white'),
            opacity=0.9
        )
    )
    
    # 创建图形
    fig = go.Figure(data=[edge_trace, edge_labels_trace, node_trace],
                   layout=go.Layout(
                        title=dict(
                            text='<b>人物关系网络图</b>',
                            font=dict(size=20, color='#2C3E50'),
                            x=0.5
                        ),
                        showlegend=False,
                        hovermode='closest',
                        margin=dict(b=40,l=40,r=80,t=80),
                        annotations=[
                            dict(
                                text="💡 拖拽节点调整位置 | 悬停查看详细信息 | 节点大小表示关系数量",
                                showarrow=False,
                                xref="paper", yref="paper",
                                x=0.5, y=-0.05,
                                xanchor='center', yanchor='top',
                                font=dict(color="#7F8C8D", size=12)
                            )
                        ],
                        xaxis=dict(
                            showgrid=False, 
                            zeroline=False, 
                            showticklabels=False,
                            range=[-1.2, 1.2]
                        ),
                        yaxis=dict(
                            showgrid=False, 
                            zeroline=False, 
                            showticklabels=False,
                            range=[-1.2, 1.2]
                        ),
                        plot_bgcolor='#F8F9FA',  # 淡灰色背景
                        paper_bgcolor='white',
                        font=dict(family="Arial, sans-serif")
                    ))
    
    # 添加关系类型图例
    legend_text = "<b>关系类型:</b><br>"
    for relation, color in relation_colors.items():
        legend_text += f"<span style='color:{color}'>●</span> {relation}<br>"
    
    fig.add_annotation(
        text=legend_text,
        xref="paper", yref="paper",
        x=0.02, y=0.98,
        xanchor='left', yanchor='top',
        showarrow=False,
        font=dict(size=11),
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="#BDC3C7",
        borderwidth=1
    )
    
    return fig

def create_relationship_summary(df):
    """创建关系统计摘要"""
    if df.empty:
        return "没有发现人物关系"
    
    total_relations = len(df)
    unique_people = set(df['person_a_name'].tolist() + df['person_b_name'].tolist())
    relation_types = df['关系类型'].value_counts()
    
    summary = f"""
    📊 **关系统计摘要**
    
    - 总关系数: {total_relations}
    - 涉及人物: {len(unique_people)} 人
    - 关系类型分布:
    """
    
    for rel_type, count in relation_types.items():
        summary += f"\n      • {rel_type}: {count} 个"
    
    return summary

def create_evidence_display(df):
    """创建证据文本的HTML显示"""
    if df.empty:
        return "<p style='text-align: center; color: #666; padding: 20px;'>暂无证据文本</p>"
    
    html = "<div style='max-height: 500px; overflow-y: auto; font-family: Arial, sans-serif;'>\n"
    html += "<h4 style='color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px;'>📝 原文证据详情</h4>\n"
    
    for idx, row in df.iterrows():
        person_a = row.get('人物A', '')
        person_b = row.get('人物B', '')
        relation = row.get('关系类型', '')
        evidence = row.get('证据文本', '')
        confidence = row.get('置信度', 0)
        
        # 如果证据文本为空，显示提示信息
        if not evidence or evidence.strip() == '':
            evidence = "<span style='color: #e74c3c; font-style: italic;'>未提取到具体证据文本</span>"
        else:
            # 高亮显示证据文本
            evidence = f'<span style="color: #2c3e50; font-weight: 500; background-color: #fff3cd; padding: 2px 4px; border-radius: 3px;">"{evidence}"</span>'
        
        html += f"<div style='border: 1px solid #bdc3c7; padding: 15px; margin: 15px 0; border-radius: 8px; background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>\n"
        html += f"<h5 style='margin: 0 0 10px 0; color: #2c3e50; font-size: 16px;'>关系 {idx + 1}: <span style='color: #3498db;'>{person_a}</span> → <span style='color: #e67e22;'>{relation}</span> → <span style='color: #3498db;'>{person_b}</span></h5>\n"
        html += f"<p style='margin: 8px 0; color: #7f8c8d;'><strong>置信度:</strong> <span style='color: #27ae60; font-weight: bold;'>{confidence:.2f}</span></p>\n"
        html += f"<div style='margin: 10px 0; padding: 12px; background-color: #fff; border-left: 4px solid #3498db; border-radius: 4px;'>\n"
        html += f"<strong style='color: #2c3e50;'>原文证据:</strong><br>{evidence}</div>\n"
        html += "</div>\n"
    
    html += "</div>"
    return html

def create_iteration_results_html(iteration_details):
    """创建迭代结果的HTML显示"""
    html = "<div style='max-height: 400px; overflow-y: auto;'>\n"
    html += "<h4>📊 各次提取详情</h4>\n"
    
    for detail in iteration_details:
        iteration = detail['iteration']
        count = detail['relations_count']
        error = detail.get('error')
        
        if error:
            html += f"<div style='border: 1px solid #ff6b6b; padding: 10px; margin: 5px 0; border-radius: 5px; background-color: #ffe0e0;'>\n"
            html += f"<strong>第 {iteration} 次提取</strong>: ❌ 失败<br>\n"
            html += f"<small>错误: {error}</small>\n"
            html += "</div>\n"
        else:
            html += f"<div style='border: 1px solid #51cf66; padding: 10px; margin: 5px 0; border-radius: 5px; background-color: #e6ffe6;'>\n"
            html += f"<strong>第 {iteration} 次提取</strong>: ✅ 成功提取 {count} 个关系<br>\n"
            
            if count > 0:
                relations = detail['relations']
                html += "<details style='margin-top: 5px;'>\n"
                html += "<summary style='cursor: pointer; color: #0066cc;'>查看详细关系</summary>\n"
                html += "<ul style='margin: 5px 0; padding-left: 20px;'>\n"
                
                for rel in relations[:5]:  # 只显示前5个
                    person_a = rel.get('person_a_name', '')
                    person_b = rel.get('person_b_name', '')
                    relation = rel.get('关系类型', '')
                    confidence = rel.get('置信度', 0)
                    html += f"<li>{person_a} → {relation} → {person_b} (置信度: {confidence:.2f})</li>\n"
                
                if len(relations) > 5:
                    html += f"<li><em>... 还有 {len(relations) - 5} 个关系</em></li>\n"
                
                html += "</ul>\n"
                html += "</details>\n"
            
            html += "</div>\n"
    
    html += "</div>"
    return html

def create_merge_analysis(total_before, total_after, final_df):
    """创建合并分析的HTML显示"""
    removed_count = total_before - total_after
    
    html = "<div style='border: 1px solid #339af0; padding: 15px; margin: 10px 0; border-radius: 8px; background-color: #e7f5ff;'>\n"
    html += "<h4>🔄 去重分析</h4>\n"
    html += f"<p><strong>合并前总数:</strong> {total_before} 个关系</p>\n"
    html += f"<p><strong>去重后总数:</strong> {total_after} 个关系</p>\n"
    html += f"<p><strong>移除重复:</strong> {removed_count} 个关系</p>\n"
    
    if total_after > 0:
        dedup_rate = (removed_count / total_before) * 100 if total_before > 0 else 0
        html += f"<p><strong>去重率:</strong> {dedup_rate:.1f}%</p>\n"
        
        # 显示关系类型统计
        if not final_df.empty:
            relation_counts = final_df['关系类型'].value_counts()
            html += "<details style='margin-top: 10px;'>\n"
            html += "<summary style='cursor: pointer; color: #0066cc;'>关系类型分布</summary>\n"
            html += "<ul style='margin: 5px 0; padding-left: 20px;'>\n"
            for rel_type, count in relation_counts.items():
                html += f"<li>{rel_type}: {count} 个</li>\n"
            html += "</ul>\n"
            html += "</details>\n"
    
    html += "</div>"
    return html

# === 辅助类和函数 ===
def create_langextract_result(parsed_data):
    """创建langextract格式的结果对象"""
    class MockResult:
        def __init__(self):
            self.extractions = []
    
    class MockExtraction:
        def __init__(self, data):
            self.attributes = {
                "person_a_name": data.get("person_a", ""),
                "person_a_role": data.get("person_a_role", ""),  # 添加角色字段
                "person_b_name": data.get("person_b", ""),
                "person_b_role": data.get("person_b_role", ""),  # 添加角色字段
                "relation_type": data.get("relation", ""),
                "evidence_span": data.get("evidence", data.get("evidence_span", "")),  # 支持多种字段名
                "confidence": data.get("confidence", 0.8)
            }
    
    result = MockResult()
    relations = parsed_data.get("relations", [])
    
    for rel in relations:
        if isinstance(rel, dict) and "person_a" in rel and "person_b" in rel:
            result.extractions.append(MockExtraction(rel))
    
    return result

def create_empty_result():
    """创建空的结果对象"""
    class MockResult:
        def __init__(self):
            self.extractions = []
    
    return MockResult()

def refresh_models():
    """刷新模型列表"""
    models = get_ollama_models()
    return gr.Dropdown(choices=models, value=models[0] if models else "gemma2:2b")

# === UI界面 ===
def launch_ui():
    """启动Gradio界面"""
    print(f"连接到Ollama服务: http://localhost:11434")
    
    # 默认提示词和示例
    default_prompt = PROMPT
    default_example = """Barack Obama is married to Michelle Obama. During his presidency, Obama worked closely with Joe Biden."""
    
    with gr.Blocks(title="人物关系提取") as demo:
        gr.Markdown("# 人物关系提取工具")
        gr.Markdown("输入文本，自动提取其中的人物关系")
        
        with gr.Tabs():
            # 主要功能标签页
            with gr.TabItem("关系提取"):
                with gr.Row():
                    with gr.Column():
                        text_input = gr.Textbox(
                            label="输入文本",
                            placeholder="请输入包含人物关系的文本...",
                            lines=8
                        )
                        
                        with gr.Row():
                            model_dropdown = gr.Dropdown(
                                choices=get_ollama_models(),
                                value=get_ollama_models()[0] if get_ollama_models() else "gemma2:2b",
                                label="选择模型",
                                allow_custom_value=True
                            )
                            refresh_btn = gr.Button("刷新模型列表", size="sm")
                        
                        custom_model_input = gr.Textbox(
                            label="自定义模型名称",
                            placeholder="如果下拉列表中没有您需要的模型，请在此输入模型名称",
                            value=""
                        )
                        
                        with gr.Row():
                            temperature_slider = gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                value=0.2,
                                step=0.1,
                                label="温度参数"
                            )
                            # 添加重复次数选择器
                            iterations_slider = gr.Slider(
                                minimum=1,
                                maximum=10,
                                value=3,
                                step=1,
                                label="提取次数"
                            )
                        
                        with gr.Row():
                            extract_btn = gr.Button("单次提取关系", variant="secondary")
                            extract_multiple_btn = gr.Button("多次提取关系", variant="primary")
                            test_btn = gr.Button("测试模型连通性", variant="secondary")
                    
                    with gr.Column():
                        result_df = gr.Dataframe(
                            label="提取结果概览",
                            headers=["人物A", "角色A", "关系类型", "人物B", "角色B", "置信度"],
                            wrap=True
                        )
                        
                        # 添加证据文本详细显示
                        evidence_display = gr.HTML(
                            label="证据文本详情",
                            value="<p>请先进行关系提取以查看证据文本</p>"
                        )
                        
                        status_text = gr.Textbox(label="状态信息", interactive=False)
                        test_result = gr.Textbox(label="连通性测试结果", interactive=False)
                        
                        # 添加识别过程显示
                        with gr.Accordion("📋 识别过程详情", open=False):
                            iteration_results = gr.HTML(label="各次提取结果")
                            merge_analysis = gr.HTML(label="合并分析")
            
            # 网络图标签页
            with gr.TabItem("关系网络图"):
                with gr.Row():
                    with gr.Column(scale=2):
                        network_plot = gr.Plot(label="人物关系网络图")
                    with gr.Column(scale=1):
                        summary_text = gr.Markdown("请先在'关系提取'标签页中提取关系")
                        
                        gr.Markdown("### 图例说明")
                        gr.Markdown("""
                        - **节点大小**: 根据连接数调整
                        - **节点颜色**: 深色表示连接数多
                        - **箭头方向**: 表示关系方向
                        - **悬停**: 查看详细信息
                        - **拖拽**: 调整节点位置
                        """)
            
            # 配置标签页
            with gr.TabItem("提示词配置"):
                gr.Markdown("### 自定义提示词和示例")
                gr.Markdown("您可以在这里修改提示词和示例，然后返回'关系提取'标签页重新运行")
                
                prompt_textbox = gr.Textbox(
                    label="提示词 (Prompt)",
                    value=default_prompt,
                    lines=15,
                    placeholder="请输入您的自定义提示词..."
                )
                
                example_textbox = gr.Textbox(
                    label="示例文本",
                    value=default_example,
                    lines=3,
                    placeholder="请输入示例文本..."
                )
                
                with gr.Row():
                    reset_prompt_btn = gr.Button("重置为默认提示词", variant="secondary")
                    save_config_btn = gr.Button("保存配置", variant="primary")
                
                config_status = gr.Textbox(label="配置状态", interactive=False)
        
        # UI功能函数
        def ui_extract_fn_enhanced(text, model_dropdown_value, custom_model, temperature, custom_prompt, example_text):
            """增强的UI提取函数，支持自定义参数和网络图"""
            try:
                if not text.strip():
                    return pd.DataFrame(), "请输入要分析的文本", go.Figure(), "请先提取关系", "", ""
                
                # 确定使用的模型
                model_id = custom_model.strip() if custom_model.strip() else model_dropdown_value
                if not model_id:
                    return pd.DataFrame(), "请选择或输入模型名称", go.Figure(), "请先提取关系", "", ""
                
                # 测试模型可用性
                model_ok, model_msg = test_model_availability(model_id)
                if not model_ok:
                    return pd.DataFrame(), f"模型测试失败: {model_msg}", go.Figure(), "请先提取关系", "", ""
                
                # 使用自定义提示词
                result = extract_relations_with_custom_prompt(text, model_id, temperature, custom_prompt, example_text)
                df = result_to_dataframe(result)
                
                if df.empty:
                    return df, "未发现人物关系", go.Figure(), "未发现人物关系", "", ""
                else:
                    # 创建网络图
                    G = create_network_graph(df)
                    network_fig = plot_network_graph(G)
                    summary = create_relationship_summary(df)
                    
                    return df, f"成功提取 {len(df)} 个关系 (使用模型: {model_id})", network_fig, summary, "", ""
            except Exception as e:
                return pd.DataFrame(), f"提取失败: {str(e)}", go.Figure(), "提取失败", "", ""
        
        def ui_extract_multiple_fn_enhanced(text, model_dropdown_value, custom_model, temperature, num_iterations, custom_prompt, example_text):
            """多次提取的UI函数"""
            try:
                if not text.strip():
                    return pd.DataFrame(), "请输入要分析的文本", go.Figure(), "请先提取关系", "", ""
                
                # 确定使用的模型
                model_id = custom_model.strip() if custom_model.strip() else model_dropdown_value
                if not model_id:
                    return pd.DataFrame(), "请选择或输入模型名称", go.Figure(), "请先提取关系", "", ""
                
                # 测试模型可用性
                model_ok, model_msg = test_model_availability(model_id)
                if not model_ok:
                    return pd.DataFrame(), f"模型测试失败: {model_msg}", go.Figure(), "请先提取关系", "", ""
                
                # 多次提取
                result = extract_relations_multiple_times(
                    text, model_id, temperature, custom_prompt, example_text, int(num_iterations)
                )
                
                final_df = result['final_result']
                iteration_details = result['iteration_details']
                total_before = result['total_before_dedup']
                total_after = result['total_after_dedup']
                
                if final_df.empty:
                    return final_df, f"完成 {int(num_iterations)} 次提取，未发现人物关系", go.Figure(), "未发现人物关系", "", ""
                else:
                    # 创建网络图
                    G = create_network_graph(final_df)
                    network_fig = plot_network_graph(G)
                    summary = create_relationship_summary(final_df)
                    
                    # 创建识别过程显示
                    iteration_html = create_iteration_results_html(iteration_details)
                    merge_html = create_merge_analysis(total_before, total_after, final_df)
                    
                    status_msg = f"完成 {int(num_iterations)} 次提取，最终获得 {len(final_df)} 个关系 (去重前: {total_before}，去重后: {total_after}) (使用模型: {model_id})"
                    
                    return final_df, status_msg, network_fig, summary, iteration_html, merge_html
            except Exception as e:
                return pd.DataFrame(), f"提取失败: {str(e)}", go.Figure(), "提取失败", "", ""
        
        def reset_prompt():
            """重置提示词为默认值"""
            return default_prompt, default_example, "已重置为默认配置"
        
        def save_config():
            """保存配置状态提示"""
            return "配置已更新，请返回'关系提取'标签页重新运行"
        
        def ui_test_model_enhanced(model_dropdown_value, custom_model):
            """增强的模型测试函数"""
            model_id = custom_model.strip() if custom_model.strip() else model_dropdown_value
            if not model_id:
                return "请选择或输入模型名称"
            
            model_ok, model_msg = test_model_availability(model_id)
            return f"模型 '{model_id}': {model_msg}"
        
        # 带证据显示的提取函数
        def ui_extract_fn_with_evidence(text, model_dropdown_value, custom_model, temperature, custom_prompt, example_text):
            df, status, network_fig, summary, iter_html, merge_html = ui_extract_fn_enhanced(
                text, model_dropdown_value, custom_model, temperature, custom_prompt, example_text
            )
            evidence_html = create_evidence_display(df)
            return df, status, network_fig, summary, iter_html, merge_html, evidence_html
        
        def ui_extract_multiple_fn_with_evidence(text, model_dropdown_value, custom_model, temperature, num_iterations, custom_prompt, example_text):
            df, status, network_fig, summary, iter_html, merge_html = ui_extract_multiple_fn_enhanced(
                text, model_dropdown_value, custom_model, temperature, num_iterations, custom_prompt, example_text
            )
            evidence_html = create_evidence_display(df)
            return df, status, network_fig, summary, iter_html, merge_html, evidence_html
        
        # 事件绑定
        extract_btn.click(
            ui_extract_fn_with_evidence,
            inputs=[text_input, model_dropdown, custom_model_input, temperature_slider, prompt_textbox, example_textbox],
            outputs=[result_df, status_text, network_plot, summary_text, iteration_results, merge_analysis, evidence_display]
        )
        
        extract_multiple_btn.click(
            ui_extract_multiple_fn_with_evidence,
            inputs=[text_input, model_dropdown, custom_model_input, temperature_slider, iterations_slider, prompt_textbox, example_textbox],
            outputs=[result_df, status_text, network_plot, summary_text, iteration_results, merge_analysis, evidence_display]
        )
        
        test_btn.click(
            ui_test_model_enhanced,
            inputs=[model_dropdown, custom_model_input],
            outputs=[test_result]
        )
        
        refresh_btn.click(
            refresh_models,
            outputs=[model_dropdown]
        )
        
        reset_prompt_btn.click(
            reset_prompt,
            outputs=[prompt_textbox, example_textbox, config_status]
        )
        
        save_config_btn.click(
            save_config,
            outputs=[config_status]
        )
    
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)

# === 主函数 ===
def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="人物关系提取工具")
    parser.add_argument("--cli", action="store_true", help="使用命令行模式")
    parser.add_argument("--text", type=str, help="要分析的文本")
    parser.add_argument("--model", type=str, default="gemma2:2b", help="使用的模型")
    parser.add_argument("--temperature", type=float, default=0.2, help="温度参数")
    
    args = parser.parse_args()
    
    if args.cli:
        # CLI模式
        if not args.text:
            print("CLI模式需要提供 --text 参数")
            return
        
        try:
            result = extract_relations(args.text, args.model, args.temperature)
            df = result_to_dataframe(result)
            
            print("\n提取结果:")
            print(df.to_string(index=False))
            
            # 保存结果
            df.to_json("relations.json", orient="records", indent=2, force_ascii=False)
            df.to_csv("relations.csv", index=False, encoding="utf-8")
            print("\n结果已保存到 relations.json 和 relations.csv")
            
        except Exception as e:
            print(f"提取失败: {e}")
    else:
        # UI模式（默认）
        print(f"连接到Ollama服务: http://localhost:11434")
        launch_ui()

if __name__ == "__main__":
    main()
