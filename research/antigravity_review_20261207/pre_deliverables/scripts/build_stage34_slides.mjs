import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const destination = path.resolve(import.meta.dirname, '..');
const contract = JSON.parse(await fs.readFile(path.join(destination, 'storyboard/逐页内容合同_v2_模型主线.json'), 'utf8'));
const helperPath = 'C:/Users/LZX/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.10035/skills/presentations/container_tools/artifact_tool_utils.mjs';
const { makeSpeakerNotesParagraphs } = await import(pathToFileURL(helperPath).href);
const colors = { navy: '#1B365D', blue: '#0077B6', ink: '#1F2937', muted: '#64748B', pale: '#EDF5FA', line: '#CBD5E1', amber: '#D97706', red: '#C0392B', white: '#FFFFFF' };
const font = 'Microsoft YaHei';

function text(slide, name, content, left, top, width, height, size = 18, color = colors.ink, bold = false, align = 'left') {
  const shape = slide.shapes.add({ name, geometry: 'textbox', position: { left, top, width, height }, fill: 'none', line: { style: 'solid', fill: 'none', width: 0 } });
  shape.text = content;
  shape.text.style = { typeface: font, fontSize: `${size}pt`, color, bold, alignment: align, verticalAlignment: 'middle', autoFit: 'none', wrap: 'square', insets: 0 };
  return shape;
}

function box(slide, name, content, left, top, width, height, fill = colors.pale, size = 18, color = colors.navy) {
  const shape = slide.shapes.add({ name, geometry: 'rect', position: { left, top, width, height }, fill, line: { style: 'solid', fill: colors.line, width: 1 } });
  shape.text = content;
  shape.text.style = { typeface: font, fontSize: `${size}pt`, color, alignment: 'center', verticalAlignment: 'middle', autoFit: 'none', wrap: 'square', insets: 6 };
  return shape;
}

function link(slide, source, target, fromSide = 'right', toSide = 'left', arrow = true) {
  return slide.shapes.connect(source, target, { fromSide, toSide, kind: 'straight', line: { style: 'solid', fill: colors.muted, width: 1.7 }, tail: { type: arrow ? 'triangle' : 'none', width: 'sm', length: 'sm' } });
}

function notes(slide, page, extra = []) {
  const sources = [
    `阶段2内容合同，${page.id}，主张索引 ${page.claim_ids.join('、')}。`,
    ...extra,
    '数字定位见 storyboard/逐页数字出处.csv 与 storyboard/图表数字取值表.csv，各项值均沿用阶段1审计。',
    `解释边界：${page.limit}`,
  ];
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues: [
    `配速预算${page.seconds}秒，尚未实际试讲。`,
    `承接：${page.bridge_in}`,
    ...page.talk_outline,
    `保留模型：${page.model_anchor}。${page.decision_reason}`,
    `转场：${page.transition}`,
  ], sources });
}

function base(presentation, id, title, subtitle, source) {
  const page = contract.pages.find(item => item.id === id);
  const slide = presentation.slides.add({ width: 1280, height: 720 });
  slide.background.fill = colors.white;
  text(slide, 'Title', title, 56, 48, 1168, 62, 30, colors.navy, true);
  if (subtitle) text(slide, 'Subtitle', subtitle, 58, 120, 1160, 52, 17, colors.muted);
  text(slide, 'Source footnote', source, 58, 681, 1124, 22, 10, colors.muted);
  text(slide, 'Page marker ' + id, id.slice(1).padStart(2, '0'), 1185, 679, 40, 24, 10, colors.muted, false, 'right');
  return { slide, page };
}

function panelHeading(slide, content, left, top, width) {
  text(slide, 'Panel heading', content, left, top, width, 38, 20, colors.navy, true);
}

function nativeTable(slide, name, values, left, top, widths, rowHeight = 72, size = 18) {
  const table = slide.tables.add({ rows: values.length, columns: widths.length, left, top, width: widths.reduce((total, value) => total + value, 0), height: rowHeight * values.length, columnWidths: widths, values });
  table.name = name;
  table.borders.assign({ style: 'solid', fill: colors.line, width: 1 });
  for (let row = 0; row < values.length; row += 1) {
    for (let column = 0; column < widths.length; column += 1) {
      const cell = table.getCell(row, column);
      cell.fill = row === 0 ? colors.navy : row % 2 ? colors.white : colors.pale;
      cell.text.style = { typeface: font, fontSize: `${size}pt`, color: row === 0 ? colors.white : colors.ink, bold: row === 0, alignment: 'left', verticalAlignment: 'middle', insets: 12 };
    }
  }
  return table;
}

function architecture(presentation) {
  const { slide, page } = base(presentation, 'P5', 'F_S用中值残差配合紧凑主干', '单主干、单分类头，126,289个参数', '来源：F_S配置、Ferret源码与架构适配记录');
  const labels = [ ['归一化RGB', '3×512×512'], ['中值残差', '3×512×512'], ['cbr1 / cbr2', '16×512²\n32×256²'], ['Stage 1', '64×128×128'], ['Stage 2', '128×64×64'], ['分类', '1×1 / GAP\nDropout / FC'] ];
  const nodes = labels.map(([heading, dimensions], index) => box(slide, `Architecture node ${index}`, `${heading}\n${dimensions}`, 58 + index * 198, 207, 176, 116, index === 1 ? '#DAEDF8' : colors.pale, 16));
  for (let index = 0; index < nodes.length - 1; index += 1) link(slide, nodes[index], nodes[index + 1]);
  panelHeading(slide, '中心置0，再对9个元素取中值', 58, 357, 430);
  const labelsGrid = ['a', 'b', 'c', 'd', '0', 'f', 'g', 'h', 'i'];
  labelsGrid.forEach((value, index) => box(slide, `Median window ${index}`, value, 62 + index % 3 * 48, 411 + Math.floor(index / 3) * 48, 45, 45, index === 4 ? '#D6EAF5' : colors.white, 18));
  text(slide, 'Residual formula', 'r = x − median₉(x̃)', 238, 417, 360, 54, 22, colors.navy, true);
  text(slide, 'Residual definition', 'x̃的窗口中心为常数0\n运算位于归一化后的空间', 238, 477, 354, 72, 16, colors.muted);
  panelHeading(slide, 'DSBlock的双膨胀路径', 647, 357, 555);
  const first = box(slide, 'DW dilation 1', 'DW 3×3\nd = 1', 650, 414, 146, 68, colors.pale, 15);
  const second = box(slide, 'DW dilation 2', 'DW 3×3\nd = 2', 650, 501, 146, 68, colors.pale, 15);
  const add = box(slide, 'Path addition', '+', 825, 458, 40, 45, colors.white, 22);
  const point = box(slide, 'Pointwise projection', 'PW 1×1\nBN / ReLU', 891, 441, 139, 80, colors.pale, 15);
  const separable = box(slide, 'Separable and skip', '可分离卷积\nBN / 跳连', 1058, 441, 145, 80, colors.pale, 15);
  link(slide, first, add); link(slide, second, add); link(slide, add, point); link(slide, point, separable);
  text(slide, 'Architecture limit', '末端空间步长为8。复用既有Ferret骨干，贡献在任务适配与匹配检验', 62, 610, 1140, 42, 16, colors.muted);
  notes(slide, page, ['scripts/architecture_methods_models_v1.py:6-90；F_S dim=32、depths=(2,2)。', 'runs/V16_F_S_s17/config.json；参数由阶段1CPU核验。Stage1和Stage2各含2个DSBlock。', '最后1×1卷积为线性层，无BN/ReLU。GAP后为128维，Dropout=0.2，FC输出1个logit。理论最大RGB感受野127×127，步长8不是独立8×8图块。']);
  return slide;
}

function processing(presentation) {
  const { slide, page } = base(presentation, 'P6', '两类对称的M处理补齐训练方案', '混合压缩与缩放顺序，同时保留37.5%的raw样本', '来源：V15处理实现、V16训练入口与F_S冻结配置');
  const types = [ ...Array(6).fill('raw'), ...Array(4).fill('direct'), ...Array(3).fill('pre'), ...Array(3).fill('mid') ];
  const typeColors = { raw: '#E2E8F0', direct: '#9AD1EA', pre: '#65B4D9', mid: '#2E87B3' };
  text(slide, 'Quota caption', '每类16张，使用相同配额与分布规则', 58, 190, 1135, 40, 20, colors.navy, true);
  for (const [row, label] of ['真实', 'AI'].entries()) {
    text(slide, `${label} label`, label, 60, 243 + row * 54, 74, 45, 18, colors.navy, true);
    types.forEach((type, index) => box(slide, `${label} slot ${index}`, '', 144 + index * 66, 245 + row * 54, 59, 40, typeColors[type]));
  }
  const quotas = [['6 raw', 148, colors.muted], ['4 direct', 550, colors.blue], ['3 pre', 815, colors.blue], ['3 mid', 1015, colors.blue]];
  quotas.forEach(([label, left, color]) => text(slide, 'Quota label ' + label, label, left, 355, 190, 36, 18, color, true));
  const chains = [['direct', ['JPEG', '512']], ['pre', ['JPEG', '缩放', '恢复512']], ['mid', ['缩放', 'JPEG', '恢复512']]];
  chains.forEach(([label, stages], row) => {
    text(slide, `Chain ${label}`, label, 60, 413 + row * 59, 110, 44, 18, colors.navy, true);
    const chainNodes = stages.map((content, column) => box(slide, `${label} stage ${column}`, content, 179 + column * 191, 410 + row * 59, 162, 45, colors.pale, 16));
    chainNodes.slice(1).forEach((node, index) => link(slide, chainNodes[index], node));
  });
  panelHeading(slide, '固定训练合同', 826, 403, 370);
  text(slide, 'Training quota', '编码总量10张\n2张Q95，8张Q75', 826, 451, 370, 66, 18);
  text(slide, 'Microbatch quota', 'micro8：4真 + 4AI\nbatch32：累积4次', 826, 526, 370, 66, 18);
  text(slide, 'Scale definition', '缩放比例0.70–0.95，随机Bilinear / Bicubic', 61, 604, 752, 40, 16, colors.muted);
  text(slide, 'Training updates', '7,000次更新，普通权重', 826, 613, 370, 34, 16, colors.blue, true);
  notes(slide, page, ['scripts/domain_v15/common.py；scripts/hypotheses_v16/runner.py；runs/V16_F_S_s17/config.json。', '质量配额和链路配额是分别分配的，图中没有把每条链固定到某个质量。两类对称不要求不同图像使用相同随机像素变换。', 'pre为JPEG后缩放并恢复512，mid为缩放后JPEG并恢复512。每类6/16 raw=37.5%，未宣称完全去除处理捷径。', '7000更新=40块×175更新，并非40个完整数据epoch。']);
  return slide;
}

function cover(presentation) {
  const page = contract.pages.find(item => item.id === 'P1');
  const slide = presentation.slides.add({ width: 1280, height: 720 });
  slide.background.fill = colors.white;
  text(slide, 'Page marker P1', '计算机视觉 PJ3', 72, 82, 900, 45, 20, colors.muted);
  text(slide, 'Title', '处理历史偏移下的\n紧凑残差图像检测', 72, 209, 1110, 196, 42, colors.navy, true);
  text(slide, 'Subtitle', '从可用基线到最终单模型F_S', 77, 439, 1100, 58, 25, colors.blue);
  const date = text(slide, 'Date', '2026年12月7日', 78, 617, 600, 32, 15, colors.muted);
  date.text.style = { typeface: font, fontSize: '15pt', color: colors.muted, italic: true, insets: 0 };
  notes(slide, page, ['无作者姓名和学号输入，因此封面不编造身份信息。按阶段2约定使用简洁学术文字封面。']);
  return slide;
}

function motivation(presentation) {
  const { slide, page } = base(presentation, 'P2', '处理历史与标签绑定，构成捷径风险', '新版文件统一为PNG，像素中的旧处理痕迹仍需核查', '来源：旧版数据审计、新旧内容匹配与测试谱系核验');
  panelHeading(slide, '旧版训练数据', 60, 207, 488);
  const real = box(slide, 'Real historical', '真实图\n4,000 / 4,000为JPEG', 60, 272, 480, 103, colors.pale, 22);
  const ai = box(slide, 'AI historical', 'AI图\n4,000 / 4,000为PNG', 60, 407, 480, 103, '#E7F1F7', 22);
  const common = box(slide, 'Current export', '当前统一导出\n512×512 PNG', 678, 329, 474, 130, colors.pale, 25);
  link(slide, real, common); link(slide, ai, common);
  text(slide, 'Historical test annotation', '旧测试对应图：965 / 1,000为JPEG', 677, 479, 504, 47, 18, colors.muted);
  text(slide, 'Motivation implication', '第一阶段先让训练覆盖历史处理，再检查输入视野', 61, 589, 1150, 56, 22, colors.blue, true);
  notes(slide, page, ['research/competition_update_20261125/dataset_audit.json、content_identity.json、test_lineage.json。', '数据属性来自旧版本，不把当前PNG后缀解释为没有压缩历史。观察只提出混杂风险，不能证明每个测试错误均来自该捷径。']);
  return slide;
}

function inputBaseline(presentation) {
  const { slide, page } = base(presentation, 'P3', '阶段一保留整图历史处理基线FI1', '先建立可用起点，再提高检测能力', '来源：历史处理比赛反馈、FI1权重选择复核与架构合同');
  panelHeading(slide, '由局部视野检查整图输入', 60, 202, 680);
  const frame = box(slide, 'Whole frame', '', 62, 264, 306, 242, '#F3F7FA');
  box(slide, 'Local crop', '局部裁块', 91, 293, 121, 96, '#D8E7F0', 17);
  text(slide, 'Whole label', '512×512整图', 95, 448, 248, 38, 19, colors.navy, true);
  const model = box(slide, 'FI1 model', '历史处理模拟\n原生512整图', 431, 318, 271, 127, colors.pale, 21);
  link(slide, frame, model);
  text(slide, 'Retained model', '保留FI1，第31轮', 815, 235, 378, 55, 23, colors.navy, true);
  text(slide, 'FI1 result', '0.669', 806, 315, 396, 108, 56, colors.blue, true);
  text(slide, 'FI1 result label', '所报外部Accuracy', 815, 434, 374, 43, 19, colors.muted);
  text(slide, 'Earlier reference', '前序HC1：0.626\n两者均处于5,600图训练阶段', 62, 545, 650, 68, 17, colors.muted);
  text(slide, 'Comparison caveat', '轮次与选择规则也变化，不能将分差全部归因于视野', 62, 626, 1140, 33, 15, colors.muted);
  notes(slide, page, ['research/history_control_v1/competition_feedback_20261125.json；research/checkpoint_selection_v1_20261126/权重选择复核与修订.md。', 'HC1为epoch150，FI1为epoch31。0.626与0.669为历史所报反馈，本轮未联网读取排行榜。结构示意不读取测试图片。']);
  return slide;
}

function strongBaseline(presentation) {
  const { slide, page } = base(presentation, 'P4', '阶段二保留强参照B0', 'NPR残差、GN32主干与轻处理L组成完整参照', '来源：B0冻结配置、官方NPR适配记录与外部反馈登记');
  const blocks = [ ['NPR', '最近邻残差'], ['GN32主干', 'ResNet前两阶段'], ['GAP + FC', '单分类分数'] ];
  const nodes = blocks.map(([title, detail], index) => box(slide, `B0 node ${index}`, `${title}\n${detail}`, 60 + index * 246, 270, 212, 125, colors.pale, 19));
  nodes.slice(1).forEach((node, index) => link(slide, nodes[index], node));
  text(slide, 'B0 result', '0.766', 866, 246, 344, 100, 52, colors.amber, true);
  text(slide, 'B0 parameter', '1,437,761参数', 874, 367, 337, 51, 24, colors.navy, true);
  text(slide, 'B0 identity', '6,800图，普通b40\n所报外部Accuracy', 875, 441, 340, 76, 18, colors.muted);
  text(slide, 'B0 processing', '轻处理L：raw与direct JPEG，不含pre / mid缩放链', 61, 464, 737, 74, 18, colors.muted);
  text(slide, 'B0 next question', '以B0为强参照，检验更少参数的紧凑残差方案', 61, 594, 1141, 51, 23, colors.blue, true);
  notes(slide, page, ['runs/P68_B0_s17/config.json；src/models/PROVENANCE.md；research/history_control_v22_20261206/historical_feedback_registry.csv。', 'NPR保留残差乘2/3，主干仅ResNet前两瓶颈阶段，不是完整ResNet50。GN32替换与轻处理L共同构成此参照。', 'FI1到B0还改变训练数据量等条件，不能把0.097分差归因于GN。紧凑骨干有更早探索，此处按研究问题组织，非宣称首次发明顺序。']);
  return slide;
}

function comparisons(presentation) {
  const { slide, page } = base(presentation, 'P7', '匹配比较支持保留中值前端与原调度', '分别检验前端替换与尾段分叉，避免用稳定性代替效果', '来源：同主干前端配置、共享b35尾段比较与外部反馈登记');
  nativeTable(slide, 'Configuration comparisons', [
    ['问题', '匹配比较', '观察与保留决定'],
    ['替换中值前端？', '同126,289参数\n同M处理与b40', 'F_S 0.773 / NPR 0.740\n保留中值前端'],
    ['采用尾段退火？', '共享b35恢复点\n仅改变末875步', '漂移下降43.29%，所报0.700\n保留原调度'],
  ], 60, 223, [277, 340, 543], 108, 18);
  text(slide, 'Comparison scope', '前端是同主干替换，尾段是配对分叉，二者分别构成证据', 62, 575, 1144, 40, 18, colors.muted);
  text(slide, 'TC caveat', '漂移来自seed17开发集，0.700为其候选所报外部成绩', 62, 628, 1144, 32, 15, colors.muted);
  notes(slide, page, ['runs/V18_A_NM_s17/config.json；scripts/representation_v18/models.py；research/history_control_v22_20261206/paired_tail_comparison.csv。', '前端比较：F_S普通b40与A_NM普通b40，外部登记0.773与0.740，单种子差3.3pp。', '尾段比较：V22_M_OLD_s17与V22_M_TC_s17共享b35的模型、优化器、RNG和数据流，末875步退火至1e-6。seed17开发漂移下降43.2862%，两种子汇总46.5242%不能与本页seed17反馈混用。', 'TC seed17 core BA -7.17pp、core AUC -0.41pp，不归因于纯阈值偏移。外部0.700来自已有用户反馈整理，非本轮排行榜拉取。']);
  return slide;
}

function probes(presentation) {
  const { slide, page } = base(presentation, 'P8', '后续探针尚未改变F_S的交付选择', '只追问额外信息是否足以形成替代方案', '来源：V23双残差收官、V24纹理分组决策与区间记录');
  nativeTable(slide, 'Replacement evidence', [
    ['尝试增加的信息', '控制与当前证据', '交付判断'],
    ['浅层双残差', '重复残差与互补残差同参\n所报均为0.759', '未超过控制'],
    ['纹理分组池化', '与同支持随机分组比较\n开发集存在局部正向信号', '尚待外部确认'],
  ], 60, 225, [310, 535, 315], 105, 18);
  text(slide, 'Probe conclusion', '当前仍保留F_S，额外设计继续作为有条件的探索', 62, 586, 1135, 57, 23, colors.blue, true);
  notes(slide, page, ['research/complementary_residual_v23_20261207/completion.json；research/v24_direction_review_20261207/复核证据.json。', 'research/texture_pooling_v24_20261207/analysis/intervals.csv；decisions/select600/seed17.json；decisions/cal600/seed17.json。', 'V23 C_DUP、C_COMP均为单模型，均所报0.759。V24纹理分组select600 U AUC +0.2372pp，95%区间[-0.0422,+0.5297]pp；cal600 +0.4607pp，95%区间[+0.1863,+0.7656]pp。两个集合不同，不混成一次重复。', 'RP_RAND、RP_CONTRAST及全量8000训练候选外部反馈仍未知。未晋级确认预算不等于证明方法普遍无效。']);
  return slide;
}

function finalModel(presentation) {
  const { slide, page } = base(presentation, 'P9', '最终交付F_S，所报准确率0.773', '126,289个参数，普通b40，固定阈值0.5', '来源：F_S与B0冻结权重配置、CPU参数核验与外部反馈登记');
  panelHeading(slide, '最终单模型配置', 61, 210, 540);
  const components = ['中心置0的3×3中值残差', 'Ferret-S紧凑主干，BN与GAP', '两类对称M处理，6,800图从零训练', '7,000次更新，单分类头输出'];
  components.forEach((content, index) => text(slide, 'Final component ' + index, content, 63, 274 + index * 65, 575, 53, 20, index === 0 ? colors.blue : colors.ink, index === 0));
  nativeTable(slide, 'Final model result', [ ['候选', '参数', '所报Acc'], ['F_S', '126,289', '0.773'], ['B0', '1,437,761', '0.766'] ], 686, 261, [112, 240, 188], 79, 19);
  text(slide, 'Parameter ratio', 'F_S参数约为B0的1 / 11.4', 686, 528, 540, 44, 20, colors.blue, true);
  text(slide, 'Final boundary', '两者结构与配方多处不同。当前记录支持候选选择，尚无跨种子最优结论', 62, 615, 1152, 42, 16, colors.muted);
  notes(slide, page, ['runs/V16_F_S_s17/config.json；runs/P68_B0_s17/config.json；阶段1实算记录.json。', '参数比1437761/126289=11.384689。所报0.773相对0.766高0.7pp，但异构比较不是单独容量消融或统计显著性结论。', 'F_S部署普通权重，无预训练、无外部图像，无新EMA/SWA，不使用测试预测数量调阈值。b40是冻结候选身份，不证明其他块不可能更好。']);
  return slide;
}

function conclusion(presentation) {
  const { slide, page } = base(presentation, 'P10', '各阶段的选择最终收敛为F_S', '处理历史提出问题，匹配实验证据支持保留配置', '来源：阶段保留模型记录、F_S完整配置与主张证据映射');
  const positions = [62, 465, 868];
  const stages = [['输入基线', 'FI1', '0.669'], ['强参照', 'B0', '0.766'], ['最终单模型', 'F_S', '0.773']];
  stages.forEach(([label, model, score], index) => {
    text(slide, 'Stage role ' + index, label, positions[index], 227, 332, 46, 21, colors.muted);
    text(slide, 'Stage model ' + index, model, positions[index], 298, 332, 77, 40, index === 2 ? colors.blue : colors.navy, true);
    text(slide, 'Stage score ' + index, score, positions[index], 403, 332, 70, 36, index === 2 ? colors.blue : colors.ink, true);
  });
  text(slide, 'Contribution', '贡献：形成任务适配的紧凑方案，并用对照解释关键取舍', 62, 532, 1152, 53, 22, colors.navy, true);
  text(slide, 'Concluding limit', '阶段成绩为历史已报反馈，跨阶段分差不作为单模块因果增益', 62, 597, 1152, 38, 16, colors.muted);
  text(slide, 'Thanks', '谢谢，欢迎提问', 869, 644, 331, 31, 18, colors.blue);
  notes(slide, page, ['storyboard/阶段保留模型与剩余问题.csv；evidence/关键指标底账.csv；evidence/主张与证据映射.csv。', '结尾不新增结构或融合主结果。不同训练量和候选选择不能画为可加总的单因素提升。阶段5再写完整口播、备用页和答辩稿。']);
  return slide;
}

const builders = { P1: cover, P2: motivation, P3: inputBaseline, P4: strongBaseline, P5: architecture, P6: processing, P7: comparisons, P8: probes, P9: finalModel, P10: conclusion };

export async function author({ presentation, input }) {
  const pageId = slide => slide.shapes.items.find(shape => shape.name?.startsWith('Page marker '))?.name.slice(12);
  if (input.refreshNotes) {
    for (const slide of presentation.slides.items) {
      const plain = slide.speakerNotes.text.replace(/数字定位见[^\n]*来源索引在本地共\d+条。/g, '数字定位见 storyboard/逐页数字出处.csv 与 storyboard/图表数字取值表.csv，各项值均沿用阶段1审计。');
      const [cueSection, sourceSection] = plain.split('\nSources\n');
      slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues: cueSection.split('\n').filter(line => line && line !== 'Notes'), sources: sourceSection.split('\n').filter(Boolean) });
    }
  }
  const added = [];
  for (const id of input.pages ?? []) {
    if (!builders[id]) throw new Error('Unknown requested page ' + id);
    if (presentation.slides.items.some(slide => pageId(slide) === id)) throw new Error('Refusing to duplicate existing page ' + id);
    const slide = builders[id](presentation);
    added.push({ page: id, id: slide.id });
  }
  if (input.reorder) {
    const records = presentation.slides.items.map(slide => ({ name: pageId(slide), id: slide.id }));
    if (records.length !== input.reorder.length) throw new Error('Reorder must preserve every current slide');
    const order = input.reorder.map(name => records.find(record => record.name === name)?.id);
    if (order.some(id => !id)) throw new Error('Missing page in reorder');
    presentation.slides.reorder(order.map(id => id.startsWith('sl/') ? id : 'sl/' + id));
  }
  const snapshot = presentation.slides.items.map(slide => ({ id: slide.id, name: pageId(slide), shapes: slide.shapes.items.map(shape => ({ name: shape.name, text: shape.text.toString(), position: shape.position })), tables: slide.tables.items.map(table => ({ id: table.id, name: table.name })), notes: slide.speakerNotes.text }));
  const auditFolder = path.join(destination, 'drafts', input.phase);
  await fs.mkdir(auditFolder, { recursive: true });
  await fs.writeFile(path.join(auditFolder, 'presentation.json'), JSON.stringify(presentation.toProto()));
  await fs.writeFile(path.join(auditFolder, 'content_snapshot.json'), JSON.stringify(snapshot, null, 2));
  if (input.render) await presentation.render(input.render === 'all' ? {} : { slide: input.render });
  return { added, pages: snapshot.map(slide => ({ id: slide.id, name: slide.name })), phase: input.phase, auditFolder };
}
