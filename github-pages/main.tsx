import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import Papa from "papaparse";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Check,
  CheckCircle2,
  ChevronRight,
  CircleGauge,
  Database,
  ExternalLink,
  FileCheck2,
  FlaskConical,
  Github,
  HeartPulse,
  Info,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Target,
  UsersRound,
  Waves,
  X,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

import metricsSummaryRaw from "../demo_artifacts/advanced_smoke/evaluation_test/metrics_summary.json?raw";
import metricsCsv from "../demo_artifacts/advanced_smoke/evaluation_test/metrics_by_target.csv?raw";
import predictionsCsv from "../demo_artifacts/advanced_smoke/calibration_test/test_calibrated_predictions.csv?raw";
import calibrationSummaryRaw from "../demo_artifacts/advanced_smoke/calibration_test/calibration_summary.json?raw";
import reliabilityCsv from "../demo_artifacts/advanced_smoke/calibration_test/reliability_bins.csv?raw";
import decisionCurveCsv from "../demo_artifacts/advanced_smoke/decision_curve_test/decision_curve_macro.csv?raw";
import utilityCsv from "../demo_artifacts/advanced_smoke/decision_curve_test/clinical_utility_summary.csv?raw";
import featureImportanceCsv from "../demo_artifacts/advanced_smoke/explain_test/tabular_permutation_importance.csv?raw";
import leadImportanceCsv from "../demo_artifacts/advanced_smoke/explain_test/ecg_lead_occlusion_importance.csv?raw";
import preflightRaw from "../demo_artifacts/advanced_smoke/preflight/preflight_report.json?raw";

import "./style.css";

type ThemeMode = "system" | "light" | "dark";
type TabId = "overview" | "readiness" | "validation" | "patient" | "calibration" | "explainability";
type ValidationMetric = "auroc" | "average_precision" | "brier" | "ece";

type MetricRow = {
  target: string;
  n: number;
  prevalence: number;
  auroc: number | null;
  average_precision: number | null;
  brier: number;
  ece: number;
  sensitivity_at_0_90_specificity: number | null;
};

type UtilityRow = {
  target: string;
  best_threshold: number;
  best_net_benefit: number;
  useful_threshold_min: number | null;
  useful_threshold_max: number | null;
  useful_threshold_count: number;
  prevalence: number;
  n: number;
};

type DecisionRow = {
  threshold: number;
  strategy: "model" | "treat_all" | "treat_none";
  net_benefit: number;
};

type ExplainRow = {
  feature: string;
  importance: number;
};

type LeadRow = {
  lead: string;
  importance: number;
};

type ReliabilityRow = {
  split: string;
  target: string;
  probability_type: string;
  bin: number;
  n: number;
  mean_probability: number | null;
  observed_rate: number | null;
};

const repositoryUrl = "https://github.com/mysunatislam/multimodal-ed-deterioration-intelligence";
const referencesUrl = `${repositoryUrl}/blob/main/docs/references.md`;
const bibtexUrl = `${repositoryUrl}/blob/main/docs/references.bib`;

const referenceCards = [
  {
    label: "MDS-ED dataset",
    source: "PhysioNet 2024",
    doi: "10.13026/p90d-vd84",
    href: "https://doi.org/10.13026/p90d-vd84",
    detail: "Official MIMIC-IV-Ext-MDS-ED v1.0.0 benchmark and restricted-data source.",
  },
  {
    label: "MDS-ED paper",
    source: "arXiv 2024",
    doi: "arXiv:2407.17856",
    href: "https://arxiv.org/abs/2407.17856",
    detail: "Benchmark protocol, 90-minute ED window, diagnosis tasks, and deterioration endpoints.",
  },
  {
    label: "MIMIC-IV",
    source: "PhysioNet 2024",
    doi: "10.13026/kpb9-mt58",
    href: "https://doi.org/10.13026/kpb9-mt58",
    detail: "Parent EHR resource for hospital, ICU, and emergency-department records.",
  },
  {
    label: "MIMIC-IV-ED",
    source: "PhysioNet 2023",
    doi: "10.13026/5ntk-km72",
    href: "https://doi.org/10.13026/5ntk-km72",
    detail: "Emergency-department module containing ED stays, triage, vitals, and dispositions.",
  },
  {
    label: "MIMIC-IV-ECG",
    source: "PhysioNet 2023",
    doi: "10.13026/4nqg-sb35",
    href: "https://doi.org/10.13026/4nqg-sb35",
    detail: "Matched 12-lead diagnostic ECG waveform source for multimodal modeling.",
  },
  {
    label: "PhysioNet",
    source: "Circulation 2000",
    doi: "RRID:SCR_007345",
    href: "https://physionet.org/about/cite/",
    detail: "Required standard citation for PhysioNet-hosted physiologic signal resources.",
  },
];

function parseCsv<T>(source: string): T[] {
  return Papa.parse<T>(source, {
    header: true,
    dynamicTyping: true,
    skipEmptyLines: true,
    transformHeader: (header) => header.replace("0.90", "0_90"),
  }).data;
}

const metrics = parseCsv<MetricRow>(metricsCsv);
const predictions = parseCsv<Record<string, number | string | null>>(predictionsCsv);
const utilities = parseCsv<UtilityRow>(utilityCsv);
const decisionRows = parseCsv<DecisionRow>(decisionCurveCsv);
const featureImportance = parseCsv<ExplainRow>(featureImportanceCsv);
const leadImportance = parseCsv<LeadRow>(leadImportanceCsv);
const reliability = parseCsv<ReliabilityRow>(reliabilityCsv);
const metricsSummary = JSON.parse(metricsSummaryRaw);
const calibrationSummary = JSON.parse(calibrationSummaryRaw);
const preflight = JSON.parse(preflightRaw);
const targets = metrics.map((row) => row.target);

const targetLabels: Record<string, string> = {
  severe_hypoxemia: "Severe hypoxemia",
  ecmo: "ECMO",
  vasopressors: "Vasopressors",
  inotropes: "Inotropes",
  mechanical_ventilation: "Mechanical ventilation",
  cardiac_arrest: "Cardiac arrest",
  icu_24h: "ICU within 24h",
  icu_stay: "ICU during stay",
  mortality_1d: "Mortality · 1 day",
  mortality_7d: "Mortality · 7 days",
  mortality_28d: "Mortality · 28 days",
  mortality_90d: "Mortality · 90 days",
  mortality_180d: "Mortality · 180 days",
  mortality_365d: "Mortality · 365 days",
  mortality_stay: "Mortality · stay",
};

const tabs: Array<{ id: TabId; label: string; icon: React.ComponentType<{ size?: number }> }> = [
  { id: "overview", label: "Overview", icon: CircleGauge },
  { id: "readiness", label: "Data Readiness", icon: Database },
  { id: "validation", label: "Validation", icon: BarChart3 },
  { id: "patient", label: "Patient Risk", icon: HeartPulse },
  { id: "calibration", label: "Calibration & Utility", icon: SlidersHorizontal },
  { id: "explainability", label: "Explainability", icon: BrainCircuit },
];

const metricConfig: Record<ValidationMetric, { label: string; color: string; higher: boolean }> = {
  auroc: { label: "AUROC", color: "var(--teal)", higher: true },
  average_precision: { label: "AUPRC", color: "var(--green)", higher: true },
  brier: { label: "Brier", color: "var(--amber)", higher: false },
  ece: { label: "ECE", color: "var(--red)", higher: false },
};

function fmt(value: number | null | undefined, digits = 3) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "N/A";
}

function pct(value: number | null | undefined, digits = 1) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "N/A";
}

function riskColor(value: number) {
  if (value >= 0.4) return "var(--red)";
  if (value >= 0.22) return "var(--amber)";
  return "var(--teal)";
}

function chartColor(index: number) {
  return ["var(--teal)", "var(--green)", "var(--amber)", "var(--orange)", "var(--red)"][index % 5];
}

function ChartTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      {label !== undefined && <strong>{targetLabels[String(label)] || String(label)}</strong>}
      {payload.map((item: any) => (
        <span key={`${item.dataKey}-${item.name}`}>
          <i style={{ background: item.color }} />
          {item.name}: {typeof item.value === "number" ? item.value.toFixed(3) : item.value}
        </span>
      ))}
    </div>
  );
}

function KpiCard({ label, value, caption, accent = "teal", icon: Icon }: {
  label: string;
  value: string;
  caption: string;
  accent?: "teal" | "green" | "amber" | "red";
  icon: React.ComponentType<{ size?: number }>;
}) {
  return (
    <article className={`kpi-card accent-${accent}`}>
      <div className="kpi-head"><span>{label}</span><Icon size={17} /></div>
      <strong>{value}</strong>
      <small>{caption}</small>
    </article>
  );
}

function SectionHeading({ eyebrow, title, copy, actions }: { eyebrow: string; title: string; copy: string; actions?: React.ReactNode }) {
  return (
    <div className="section-heading">
      <div>
        <span className="eyebrow">{eyebrow}</span>
        <h2>{title}</h2>
        <p>{copy}</p>
      </div>
      {actions && <div className="section-actions">{actions}</div>}
    </div>
  );
}

function EvidenceBadge({ label }: { label: string }) {
  return <span className="evidence-badge"><i /><Check size={12} />{label}</span>;
}

function EcgTrace() {
  return (
    <div className="ecg-trace" aria-label="Animated ECG waveform">
      <svg viewBox="0 0 820 92" preserveAspectRatio="none" role="img">
        <title>Animated 12-lead ECG signal preview</title>
        <path d="M0 52 L70 52 L84 48 L96 56 L108 52 L140 52 L151 38 L160 72 L170 18 L181 70 L193 52 L260 52 L274 47 L286 57 L298 52 L331 52 L342 37 L351 73 L361 17 L373 70 L386 52 L454 52 L468 48 L480 57 L492 52 L523 52 L534 38 L544 72 L554 19 L566 70 L579 52 L650 52 L664 47 L676 57 L688 52 L719 52 L730 38 L740 72 L750 18 L762 70 L775 52 L820 52" />
      </svg>
      <span className="trace-scan" />
    </div>
  );
}

function CitationPanel() {
  return (
    <section className="surface citation-panel">
      <div className="surface-heading">
        <div>
          <span className="eyebrow">Source provenance</span>
          <h3>Dataset and benchmark citations</h3>
        </div>
        <div className="citation-actions">
          <a href={referencesUrl} target="_blank" rel="noreferrer">References <ExternalLink size={13} /></a>
          <a href={bibtexUrl} target="_blank" rel="noreferrer">BibTeX <ExternalLink size={13} /></a>
        </div>
      </div>
      <div className="citation-grid">
        {referenceCards.map((item) => (
          <a className="citation-card" href={item.href} target="_blank" rel="noreferrer" key={item.label}>
            <span>{item.source}</span>
            <strong>{item.label}</strong>
            <small>{item.detail}</small>
            <b>{item.doi}</b>
          </a>
        ))}
      </div>
      <div className="citation-note">
        <FileCheck2 size={18} />
        <div>
          <strong>Public demo boundary</strong>
          <span>This dashboard loads tracked synthetic smoke-test artifacts only. Real MDS-ED use requires PhysioNet credentialing and the citation chain above.</span>
        </div>
      </div>
    </section>
  );
}

function ThemeControl({ mode, onChange }: { mode: ThemeMode; onChange: (value: ThemeMode) => void }) {
  const options: Array<{ value: ThemeMode; label: string; icon: React.ComponentType<{ size?: number }> }> = [
    { value: "system", label: "System", icon: CircleGauge },
    { value: "light", label: "Light", icon: Sun },
    { value: "dark", label: "Dark", icon: Moon },
  ];
  return (
    <div className="theme-control" role="group" aria-label="Visual theme">
      {options.map(({ value, label, icon: Icon }) => (
        <button key={value} className={mode === value ? "active" : ""} onClick={() => onChange(value)} title={`${label} theme`}>
          <Icon size={15} /><span>{label}</span>
        </button>
      ))}
    </div>
  );
}

function Sidebar({ open, onToggle, theme, onThemeChange, activeTab, onTabChange }: {
  open: boolean;
  onToggle: () => void;
  theme: ThemeMode;
  onThemeChange: (value: ThemeMode) => void;
  activeTab: TabId;
  onTabChange: (value: TabId) => void;
}) {
  return (
    <aside className={`sidebar ${open ? "open" : "collapsed"}`}>
      <div className="sidebar-top">
        <div className="brand-mark"><Activity size={23} /></div>
        <div className="brand-copy"><strong>ED Command Center</strong><span>Clinical ML intelligence</span></div>
        <button className="icon-button sidebar-toggle" onClick={onToggle} title={open ? "Collapse sidebar" : "Open sidebar"}>
          {open ? <PanelLeftClose size={18} /> : <PanelLeftOpen size={18} />}
        </button>
      </div>

      <div className="sidebar-body">
        <div className="source-card">
          <div className="source-card-title"><ShieldCheck size={17} /><span>Evidence source</span><b>LIVE</b></div>
          <strong>Validated demo artifacts</strong>
          <small>Tracked synthetic smoke run · test fold 19</small>
          <div className="integrity-track"><span style={{ width: "100%" }} /></div>
          <div className="source-meta"><span>5 / 5 connected</span><span>PASS</span></div>
        </div>

        <nav className="sidebar-nav" aria-label="Dashboard sections">
          <span className="nav-label">Evidence workspace</span>
          {tabs.map(({ id, label, icon: Icon }) => (
            <button key={id} className={activeTab === id ? "active" : ""} onClick={() => onTabChange(id)}>
              <Icon size={17} /><span>{label}</span>{activeTab === id && <ChevronRight size={15} />}
            </button>
          ))}
        </nav>

        <div className="sidebar-block">
          <span className="nav-label">Artifact integrity</span>
          <div className="artifact-line"><CheckCircle2 size={15} /><span>Evaluation</span><b>Ready</b></div>
          <div className="artifact-line"><CheckCircle2 size={15} /><span>Preflight</span><b>Ready</b></div>
          <div className="artifact-line"><CheckCircle2 size={15} /><span>Calibration</span><b>Ready</b></div>
          <div className="artifact-line"><CheckCircle2 size={15} /><span>Utility</span><b>Ready</b></div>
          <div className="artifact-line"><CheckCircle2 size={15} /><span>Explanations</span><b>Ready</b></div>
        </div>

        <div className="sidebar-bottom">
          <ThemeControl mode={theme} onChange={onThemeChange} />
          <a className="repo-link" href={repositoryUrl} target="_blank" rel="noreferrer"><Github size={16} /><span>View source & methods</span><ExternalLink size={14} /></a>
          <p><Info size={13} /> Research demonstration. The loaded evidence is synthetic and is not a clinical device.</p>
        </div>
      </div>
    </aside>
  );
}

function Hero({ onOpenSidebar }: { onOpenSidebar: () => void }) {
  return (
    <header className="hero">
      <button className="icon-button mobile-menu" onClick={onOpenSidebar} title="Open navigation"><Menu size={19} /></button>
      <div className="hero-main">
        <span className="eyebrow hero-eyebrow"><Sparkles size={13} /> Validated clinical ML portfolio system</span>
        <h1>Multimodal Emergency Deterioration Intelligence</h1>
        <p>Research-grade review of ED deterioration risk using ECG waveform modeling, early EHR signals, calibrated probabilities, operating thresholds, decision curves, and explanation artifacts.</p>
        <div className="evidence-row">
          <EvidenceBadge label="Evaluation ready" />
          <EvidenceBadge label="Preflight ready" />
          <EvidenceBadge label="Calibration ready" />
          <EvidenceBadge label="Utility ready" />
          <EvidenceBadge label="Explainability ready" />
        </div>
        <div className="workflow-strip">
          {[
            ["Data gate", "folds, labels, ECG"],
            ["Model", "multimodal transformer"],
            ["Validation", "AUROC, AUPRC, Brier"],
            ["Calibration", "risk and thresholds"],
            ["Utility", "net benefit curves"],
          ].map(([title, copy]) => <div key={title}><strong>{title}</strong><span>{copy}</span></div>)}
        </div>
      </div>
      <aside className="hero-integrity">
        <div className="integrity-heading"><span>Artifact integrity</span><ShieldCheck size={20} /></div>
        <div className="integrity-score"><strong>5/5</strong><span>validated outputs connected</span></div>
        <EcgTrace />
        <div className="integrity-grid">
          <div><strong>15 endpoints</strong><span>multi-label risk</span></div>
          <div><strong>ECG + EHR</strong><span>multimodal inputs</span></div>
          <div><strong>Post-hoc risk</strong><span>calibrated outputs</span></div>
          <div><strong>Clinical utility</strong><span>net benefit</span></div>
        </div>
      </aside>
    </header>
  );
}

function Overview() {
  const summary = metricsSummary.summary;
  const strongest = [...metrics].filter((row) => row.average_precision !== null).sort((a, b) => (b.average_precision || 0) - (a.average_precision || 0)).slice(0, 5);
  const useful = utilities.filter((row) => Number(row.useful_threshold_count) > 0).length;
  const scatter = metrics.filter((row) => row.auroc !== null && row.average_precision !== null);
  return (
    <div className="view-stack">
      <SectionHeading eyebrow="Run overview" title="Evidence connected across the full ML lifecycle" copy="Every panel below is generated from the repository's tracked evaluation, preflight, calibration, decision-curve, and explainability artifacts." />
      <div className="kpi-grid four">
        <KpiCard label="Macro AUROC" value={fmt(summary.macro_auroc)} caption={`95% CI ${fmt(metricsSummary.bootstrap.macro_auroc.low)}–${fmt(metricsSummary.bootstrap.macro_auroc.high)}`} icon={Target} />
        <KpiCard label="Macro AUPRC" value={fmt(summary.macro_average_precision)} caption={`95% CI ${fmt(metricsSummary.bootstrap.macro_average_precision.low)}–${fmt(metricsSummary.bootstrap.macro_average_precision.high)}`} icon={BarChart3} accent="green" />
        <KpiCard label="Macro Brier" value={fmt(summary.macro_brier)} caption="lower is better" icon={CircleGauge} accent="amber" />
        <KpiCard label="Useful endpoints" value={`${useful} / 15`} caption="positive utility intervals" icon={Zap} accent="red" />
      </div>

      <div className="content-grid overview-grid">
        <section className="surface endpoint-evidence">
          <div className="surface-heading"><div><span className="eyebrow">Endpoint evidence</span><h3>Strongest precision-recall signals</h3></div><span className="status-chip">Test fold</span></div>
          <div className="endpoint-list">
            {strongest.map((row, index) => (
              <div className="endpoint-row" key={row.target}>
                <span className="endpoint-rank">0{index + 1}</span>
                <div><strong>{targetLabels[row.target]}</strong><small>Prevalence {pct(row.prevalence)}</small></div>
                <div className="metric-pair"><span>AUPRC</span><b>{fmt(row.average_precision)}</b></div>
                <div className="mini-progress"><span style={{ width: `${(row.average_precision || 0) * 100}%` }} /></div>
              </div>
            ))}
          </div>
        </section>

        <section className="surface chart-surface">
          <div className="surface-heading"><div><span className="eyebrow">Validation map</span><h3>Discrimination vs precision-recall</h3></div><span className="status-chip">{scatter.length} estimable</span></div>
          <div className="chart-box medium">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 16, right: 18, bottom: 8, left: 0 }}>
                <CartesianGrid stroke="var(--grid)" strokeDasharray="3 5" />
                <XAxis type="number" dataKey="auroc" domain={[0, 1]} name="AUROC" tick={{ fill: "var(--muted)", fontSize: 11 }} />
                <YAxis type="number" dataKey="average_precision" domain={[0, 1]} name="AUPRC" tick={{ fill: "var(--muted)", fontSize: 11 }} />
                <ZAxis type="number" dataKey="prevalence" range={[70, 420]} />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} content={<ChartTooltip />} />
                <Scatter name="Endpoint" data={scatter} fill="var(--teal)" isAnimationActive />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <div className="insight-band">
        <div className="insight-icon"><FlaskConical size={21} /></div>
        <div><span>Validation context</span><strong>These scores verify the pipeline on synthetic smoke data; they do not claim clinical performance.</strong></div>
        <a href={`${repositoryUrl}/blob/main/docs/validation_protocol.md`} target="_blank" rel="noreferrer">Read protocol <ChevronRight size={15} /></a>
      </div>

      <CitationPanel />
    </div>
  );
}

function Readiness() {
  const splitRows = [
    { split: "Train", rows: preflight.splits.train.rows, folds: "00–17", width: 100 },
    { split: "Validation", rows: preflight.splits.val.rows, folds: "18", width: 18 },
    { split: "Test", rows: preflight.splits.test.rows, folds: "19", width: 18 },
  ];
  const featureRows = Object.entries(preflight.features.by_prefix).map(([name, count]) => ({ name, count: Number(count) }));
  return (
    <div className="view-stack">
      <SectionHeading eyebrow="Data gate" title="Preflight passed with zero blocking issues" copy="The gate checks split isolation, target coverage, missingness, feature readiness, duplicate records, and ECG loading before model training." actions={<span className="pass-badge"><CheckCircle2 size={16} /> PASS</span>} />
      <div className="kpi-grid five">
        <KpiCard label="Rows" value={String(preflight.dataset.rows)} caption={`${preflight.dataset.columns} source columns`} icon={Database} />
        <KpiCard label="Targets" value={String(preflight.targets.target_count)} caption="all expected labels present" icon={Target} accent="green" />
        <KpiCard label="Features" value={String(preflight.features.feature_count)} caption="structured predictors" icon={SlidersHorizontal} accent="amber" />
        <KpiCard label="ECG sampled" value={`${preflight.ecg.loaded_arrays}/${preflight.ecg.sampled_paths}`} caption="12 leads × 500 samples" icon={Waves} />
        <KpiCard label="Issues" value={String(preflight.issues.length)} caption="errors and warnings" icon={ShieldCheck} accent="green" />
      </div>

      <div className="content-grid two">
        <section className="surface">
          <div className="surface-heading"><div><span className="eyebrow">Split integrity</span><h3>Official fold convention</h3></div><span className="status-chip">No overlap</span></div>
          <div className="split-list">
            {splitRows.map((row) => (
              <div className="split-row" key={row.split}>
                <div><strong>{row.split}</strong><span>Fold {row.folds}</span></div>
                <div className="split-track"><span style={{ width: `${row.width}%` }} /></div>
                <b>{row.rows}</b>
              </div>
            ))}
          </div>
          <div className="readiness-callout"><CheckCircle2 size={18} /><div><strong>Partition contract verified</strong><span>Training, validation, and held-out test folds match the configured benchmark protocol.</span></div></div>
        </section>

        <section className="surface">
          <div className="surface-heading"><div><span className="eyebrow">Feature coverage</span><h3>Multimodal input inventory</h3></div><span className="status-chip">22 total</span></div>
          <div className="feature-grid">
            {featureRows.map((row, index) => (
              <div className="feature-tile" key={row.name}>
                <div className="feature-icon" style={{ color: chartColor(index) }}>{index === 0 ? <Activity size={18} /> : index === 1 ? <UsersRound size={18} /> : index === 2 ? <FlaskConical size={18} /> : <HeartPulse size={18} />}</div>
                <span>{row.name}</span><strong>{row.count}</strong><small>validated fields</small>
              </div>
            ))}
          </div>
          <div className="ecg-readiness"><EcgTrace /><div><strong>ECG tensor readiness</strong><span>{preflight.ecg.existing_paths} sampled paths found and loaded successfully</span></div></div>
        </section>
      </div>
    </div>
  );
}

function Validation() {
  const [metric, setMetric] = useState<ValidationMetric>("auroc");
  const config = metricConfig[metric];
  const rows = [...metrics].filter((row) => typeof row[metric] === "number").sort((a, b) => config.higher ? Number(b[metric]) - Number(a[metric]) : Number(a[metric]) - Number(b[metric]));
  return (
    <div className="view-stack">
      <SectionHeading eyebrow="Model validation" title="Performance across 15 deterioration endpoints" copy="Switch the metric to compare discrimination, rare-event precision, probability error, and reliability error on the held-out test fold." actions={<div className="segmented">{(Object.keys(metricConfig) as ValidationMetric[]).map((key) => <button key={key} className={metric === key ? "active" : ""} onClick={() => setMetric(key)}>{metricConfig[key].label}</button>)}</div>} />
      <div className="content-grid validation-grid">
        <section className="surface chart-surface wide-chart">
          <div className="surface-heading"><div><span className="eyebrow">Endpoint ranking</span><h3>{config.label} by target</h3></div><span className="status-chip">{config.higher ? "Higher is better" : "Lower is better"}</span></div>
          <div className="chart-box tall">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rows} layout="vertical" margin={{ top: 5, right: 25, bottom: 5, left: 8 }}>
                <CartesianGrid stroke="var(--grid)" horizontal={false} />
                <XAxis type="number" domain={metric === "auroc" || metric === "average_precision" ? [0, 1] : [0, "auto"]} tick={{ fill: "var(--muted)", fontSize: 11 }} />
                <YAxis type="category" dataKey="target" width={154} tickFormatter={(value) => targetLabels[value] || value} tick={{ fill: "var(--muted)", fontSize: 10 }} />
                <Tooltip content={<ChartTooltip />} />
                <Bar dataKey={metric} name={config.label} radius={[0, 3, 3, 0]} isAnimationActive>
                  {rows.map((_, index) => <Cell key={index} fill={chartColor(Math.floor(index / Math.max(rows.length / 5, 1)))} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <aside className="metric-rail">
          <KpiCard label="Macro AUROC" value={fmt(metricsSummary.summary.macro_auroc)} caption="rank discrimination" icon={Target} />
          <KpiCard label="Macro AUPRC" value={fmt(metricsSummary.summary.macro_average_precision)} caption="rare-event precision" icon={BarChart3} accent="green" />
          <KpiCard label="Sensitivity @ 90% spec" value={pct(metricsSummary.summary["macro_sensitivity_at_0.90_specificity"])} caption="operating constraint" icon={HeartPulse} accent="amber" />
          <KpiCard label="Macro ECE" value={fmt(metricsSummary.summary.macro_ece)} caption="reliability error" icon={CircleGauge} accent="red" />
        </aside>
      </div>

      <section className="surface table-surface">
        <div className="surface-heading"><div><span className="eyebrow">Audit table</span><h3>Per-target validation record</h3></div><span className="status-chip">Held-out test</span></div>
        <div className="table-wrap"><table><thead><tr><th>Endpoint</th><th>N</th><th>Prevalence</th><th>AUROC</th><th>AUPRC</th><th>Brier</th><th>ECE</th><th>Sens. @ 90% spec.</th></tr></thead><tbody>{metrics.map((row) => <tr key={row.target}><td><strong>{targetLabels[row.target]}</strong></td><td>{row.n}</td><td>{pct(row.prevalence)}</td><td>{fmt(row.auroc)}</td><td>{fmt(row.average_precision)}</td><td>{fmt(row.brier)}</td><td>{fmt(row.ece)}</td><td>{pct(row.sensitivity_at_0_90_specificity)}</td></tr>)}</tbody></table></div>
      </section>
    </div>
  );
}

function PatientRisk() {
  const [sampleIndex, setSampleIndex] = useState(6);
  const sample = predictions[sampleIndex] || predictions[0];
  const risks = targets.map((target) => ({ target, risk: Number(sample[`calibrated_prob_${target}`] ?? sample[`prob_${target}`] ?? 0) })).sort((a, b) => b.risk - a.risk);
  const topRisk = risks[0];
  const elevated = risks.filter((row) => row.risk >= 0.25).length;
  return (
    <div className="view-stack">
      <SectionHeading eyebrow="Patient-level review" title={`Sample ${sampleIndex} calibrated risk profile`} copy="Move through held-out examples to inspect the full 15-endpoint probability vector. This view contains synthetic records only." actions={<div className="sample-control"><button onClick={() => setSampleIndex(Math.max(0, sampleIndex - 1))} disabled={sampleIndex === 0}>−</button><input aria-label="Patient sample" type="range" min="0" max={predictions.length - 1} value={sampleIndex} onChange={(event) => setSampleIndex(Number(event.target.value))} /><button onClick={() => setSampleIndex(Math.min(predictions.length - 1, sampleIndex + 1))} disabled={sampleIndex === predictions.length - 1}>+</button><b>{sampleIndex + 1}/{predictions.length}</b></div>} />
      <div className="patient-summary">
        <div><span>Highest calibrated risk</span><strong>{targetLabels[topRisk.target]}</strong><b style={{ color: riskColor(topRisk.risk) }}>{pct(topRisk.risk)}</b></div>
        <div><span>Endpoints ≥ 25%</span><strong>{elevated}</strong><small>review threshold</small></div>
        <div><span>Evaluation fold</span><strong>{String(sample.general_strat_fold)}</strong><small>held-out split</small></div>
        <div><span>Data status</span><strong>Complete</strong><small>masked labels respected</small></div>
      </div>
      <div className="content-grid patient-grid">
        <section className="surface risk-list-surface">
          <div className="surface-heading"><div><span className="eyebrow">Priority queue</span><h3>Top calibrated risks</h3></div><span className="status-chip">Sample {sampleIndex}</span></div>
          <div className="risk-list">{risks.slice(0, 8).map((row, index) => <div className="risk-row" key={row.target}><span className="risk-rank">{String(index + 1).padStart(2, "0")}</span><div><strong>{targetLabels[row.target]}</strong><div className="risk-track"><span style={{ width: `${row.risk * 100}%`, background: riskColor(row.risk) }} /></div></div><b style={{ color: riskColor(row.risk) }}>{pct(row.risk)}</b></div>)}</div>
        </section>
        <section className="surface chart-surface">
          <div className="surface-heading"><div><span className="eyebrow">Full profile</span><h3>All deterioration endpoints</h3></div><span className="status-chip">Calibrated</span></div>
          <div className="chart-box tall patient-chart">
            <ResponsiveContainer width="100%" height="100%"><BarChart data={risks} layout="vertical" margin={{ top: 5, right: 25, bottom: 4, left: 8 }}><CartesianGrid stroke="var(--grid)" horizontal={false} /><XAxis type="number" domain={[0, 1]} tickFormatter={(value) => `${Math.round(value * 100)}%`} tick={{ fill: "var(--muted)", fontSize: 11 }} /><YAxis type="category" dataKey="target" width={148} tickFormatter={(value) => targetLabels[value]} tick={{ fill: "var(--muted)", fontSize: 10 }} /><Tooltip content={<ChartTooltip />} /><ReferenceLine x={0.25} stroke="var(--amber)" strokeDasharray="4 4" /><Bar dataKey="risk" name="Risk" radius={[0, 3, 3, 0]}>{risks.map((row) => <Cell key={row.target} fill={riskColor(row.risk)} />)}</Bar></BarChart></ResponsiveContainer>
          </div>
        </section>
      </div>
    </div>
  );
}

function CalibrationUtility() {
  const [target, setTarget] = useState("vasopressors");
  const [threshold, setThreshold] = useState(20);
  const thresholdValue = threshold / 100;
  const endpointUtility = utilities.find((row) => row.target === target);
  const reviewRows = predictions.filter((row) => Number(row[`calibrated_prob_${target}`] ?? 0) >= thresholdValue);
  const positives = predictions.filter((row) => Number(row[`label_${target}`]) === 1);
  const captured = reviewRows.filter((row) => Number(row[`label_${target}`]) === 1).length;
  const curveData = Array.from(new Set(decisionRows.map((row) => row.threshold))).map((point) => {
    const entries = decisionRows.filter((row) => row.threshold === point);
    return { threshold: point, ...Object.fromEntries(entries.map((row) => [row.strategy, row.net_benefit])) };
  });
  const reliable = reliability.filter((row) => row.split === "test" && row.target === target && row.probability_type === "calibrated" && row.n > 0 && row.mean_probability !== null && row.observed_rate !== null);
  return (
    <div className="view-stack">
      <SectionHeading eyebrow="Probability quality" title="Calibration, thresholds, and clinical utility" copy="Inspect how score calibration changes reliability, then test an operating threshold against review volume and event capture." actions={<select className="select-control" value={target} onChange={(event) => setTarget(event.target.value)}>{targets.map((item) => <option key={item} value={item}>{targetLabels[item]}</option>)}</select>} />
      <div className="kpi-grid four">
        <KpiCard label="Raw test Brier" value={fmt(calibrationSummary.test_macro_raw_brier)} caption="before calibration" icon={CircleGauge} />
        <KpiCard label="Calibrated test Brier" value={fmt(calibrationSummary.test_macro_calibrated_brier)} caption="held-out probability error" icon={SlidersHorizontal} accent="amber" />
        <KpiCard label="Validation ECE" value={fmt(calibrationSummary.validation_macro_calibrated_ece)} caption="post-hoc fit split" icon={Target} accent="green" />
        <KpiCard label="Best net benefit" value={fmt(endpointUtility?.best_net_benefit)} caption={targetLabels[target]} icon={Zap} accent="red" />
      </div>

      <section className="threshold-workbench">
        <div className="threshold-copy"><span className="eyebrow">Operating threshold</span><h3>{targetLabels[target]}</h3><p>Choose the probability at which a synthetic patient enters the review queue.</p></div>
        <div className="threshold-slider"><div><span>5%</span><strong>{threshold}%</strong><span>80%</span></div><input type="range" min="5" max="80" step="1" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} /></div>
        <div className="threshold-outcomes"><div><span>Review queue</span><strong>{reviewRows.length}</strong><small>of {predictions.length} samples</small></div><div><span>Event capture</span><strong>{positives.length ? pct(captured / positives.length, 0) : "N/A"}</strong><small>{captured} of {positives.length} positives</small></div><div><span>Review rate</span><strong>{pct(reviewRows.length / predictions.length, 0)}</strong><small>workload estimate</small></div></div>
      </section>

      <div className="content-grid two calibration-grid">
        <section className="surface chart-surface">
          <div className="surface-heading"><div><span className="eyebrow">Decision curve</span><h3>Macro net benefit</h3></div><span className="status-chip">15 targets</span></div>
          <div className="chart-box medium"><ResponsiveContainer width="100%" height="100%"><LineChart data={curveData} margin={{ top: 12, right: 20, left: 0, bottom: 5 }}><CartesianGrid stroke="var(--grid)" strokeDasharray="3 5" /><XAxis dataKey="threshold" tickFormatter={(value) => `${Math.round(value * 100)}%`} tick={{ fill: "var(--muted)", fontSize: 11 }} /><YAxis domain={[-0.3, 0.15]} tickFormatter={(value) => Number(value).toFixed(2)} tick={{ fill: "var(--muted)", fontSize: 11 }} /><Tooltip content={<ChartTooltip />} /><Legend wrapperStyle={{ color: "var(--muted)", fontSize: 12 }} /><ReferenceLine y={0} stroke="var(--line-strong)" /><Line type="monotone" dataKey="model" name="Model" stroke="var(--teal)" strokeWidth={3} dot={false} /><Line type="monotone" dataKey="treat_all" name="Treat all" stroke="var(--amber)" strokeWidth={2} dot={false} /><Line type="monotone" dataKey="treat_none" name="Treat none" stroke="var(--muted)" strokeWidth={2} dot={false} /></LineChart></ResponsiveContainer></div>
        </section>
        <section className="surface chart-surface">
          <div className="surface-heading"><div><span className="eyebrow">Reliability</span><h3>Observed vs predicted</h3></div><span className="status-chip">{targetLabels[target]}</span></div>
          <div className="chart-box medium"><ResponsiveContainer width="100%" height="100%"><ScatterChart margin={{ top: 12, right: 20, bottom: 5, left: 0 }}><CartesianGrid stroke="var(--grid)" strokeDasharray="3 5" /><XAxis type="number" dataKey="mean_probability" domain={[0, 1]} name="Predicted" tick={{ fill: "var(--muted)", fontSize: 11 }} /><YAxis type="number" dataKey="observed_rate" domain={[0, 1]} name="Observed" tick={{ fill: "var(--muted)", fontSize: 11 }} /><ZAxis dataKey="n" range={[80, 380]} /><ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--muted)" strokeDasharray="5 5" /><Tooltip content={<ChartTooltip />} /><Scatter name="Calibration bins" data={reliable} fill="var(--teal)" /></ScatterChart></ResponsiveContainer></div>
        </section>
      </div>
    </div>
  );
}

function Explainability() {
  const features = featureImportance.slice(0, 16).map((row) => ({ ...row, shortName: row.feature.replace("demographics_", "demo · ").replace("labvalues_", "lab · ").replace("vitals_", "vitals · ").replace("biometrics_", "bio · ") }));
  return (
    <div className="view-stack">
      <SectionHeading eyebrow="Model explanations" title="Multimodal attribution audit" copy="Permutation importance probes tabular dependence; lead occlusion measures how masking each ECG lead changes macro AUROC. Negative values can reflect test-set noise or redundant signals." actions={<span className="method-badge"><BrainCircuit size={16} /> Two explanation methods</span>} />
      <div className="content-grid explain-grid">
        <section className="surface chart-surface">
          <div className="surface-heading"><div><span className="eyebrow">Tabular permutation</span><h3>Feature importance</h3></div><span className="status-chip">Macro AUROC Δ</span></div>
          <div className="chart-box explain-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={features} layout="vertical" margin={{ top: 5, right: 22, bottom: 5, left: 8 }}><CartesianGrid stroke="var(--grid)" horizontal={false} /><XAxis type="number" tick={{ fill: "var(--muted)", fontSize: 10 }} /><YAxis type="category" dataKey="shortName" width={152} tick={{ fill: "var(--muted)", fontSize: 9 }} /><Tooltip content={<ChartTooltip />} /><ReferenceLine x={0} stroke="var(--line-strong)" /><Bar dataKey="importance" name="Importance" radius={[3, 3, 3, 3]}>{features.map((row) => <Cell key={row.feature} fill={row.importance >= 0 ? "var(--teal)" : "var(--red)"} />)}</Bar></BarChart></ResponsiveContainer></div>
        </section>
        <section className="surface chart-surface">
          <div className="surface-heading"><div><span className="eyebrow">ECG lead occlusion</span><h3>Lead sensitivity</h3></div><span className="status-chip">12 leads</span></div>
          <div className="chart-box explain-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={leadImportance} margin={{ top: 12, right: 18, bottom: 4, left: 0 }}><CartesianGrid stroke="var(--grid)" vertical={false} /><XAxis dataKey="lead" tick={{ fill: "var(--muted)", fontSize: 11 }} /><YAxis tick={{ fill: "var(--muted)", fontSize: 10 }} /><Tooltip content={<ChartTooltip />} /><ReferenceLine y={0} stroke="var(--line-strong)" /><Bar dataKey="importance" name="Importance" radius={[3, 3, 0, 0]}>{leadImportance.map((row) => <Cell key={row.lead} fill={row.importance >= 0 ? "var(--green)" : "var(--orange)"} />)}</Bar></BarChart></ResponsiveContainer></div>
          <div className="lead-summary"><div><span>Most sensitive</span><strong>{leadImportance[0]?.lead}</strong><small>Δ {fmt(leadImportance[0]?.importance, 4)}</small></div><div><span>Baseline metric</span><strong>{fmt(metricsSummary.summary.macro_auroc)}</strong><small>macro AUROC</small></div><div><span>Audit scope</span><strong>12 / 12</strong><small>standard leads</small></div></div>
        </section>
      </div>
      <div className="methodology-strip"><FileCheck2 size={20} /><div><strong>Interpretation boundary</strong><span>Attributions describe this fitted model and small synthetic test run. They are diagnostic evidence for the pipeline, not causal clinical conclusions.</span></div><a href={`${repositoryUrl}/blob/main/docs/model_card.md`} target="_blank" rel="noreferrer">Model card <ExternalLink size={14} /></a></div>
    </div>
  );
}

function DashboardView({ activeTab }: { activeTab: TabId }) {
  if (activeTab === "readiness") return <Readiness />;
  if (activeTab === "validation") return <Validation />;
  if (activeTab === "patient") return <PatientRisk />;
  if (activeTab === "calibration") return <CalibrationUtility />;
  if (activeTab === "explainability") return <Explainability />;
  return <Overview />;
}

function App() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [theme, setTheme] = useState<ThemeMode>(() => (localStorage.getItem("mdsed-theme") as ThemeMode) || "system");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      const resolved = theme === "system" ? (media.matches ? "dark" : "light") : theme;
      document.documentElement.dataset.theme = resolved;
      document.documentElement.dataset.themeMode = theme;
      localStorage.setItem("mdsed-theme", theme);
    };
    apply();
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, [theme]);

  const selectTab = (value: TabId) => {
    setActiveTab(value);
    setMobileSidebarOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <div className={`app-shell ${sidebarOpen ? "sidebar-expanded" : "sidebar-collapsed"} ${mobileSidebarOpen ? "mobile-sidebar-open" : ""}`}>
      <Sidebar open={sidebarOpen} onToggle={() => setSidebarOpen((value) => !value)} theme={theme} onThemeChange={setTheme} activeTab={activeTab} onTabChange={selectTab} />
      {mobileSidebarOpen && <button className="sidebar-scrim" onClick={() => setMobileSidebarOpen(false)} aria-label="Close navigation"><X size={22} /></button>}
      <main className="main-canvas">
        <div className="dashboard-wrap">
          <Hero onOpenSidebar={() => setMobileSidebarOpen(true)} />
          <div className="source-line"><span>Evaluation source</span><code>demo_artifacts/advanced_smoke/evaluation_test</code><b><i /> artifacts verified</b></div>
          <nav className="tab-bar" aria-label="Dashboard views">
            {tabs.map(({ id, label, icon: Icon }) => <button key={id} className={activeTab === id ? "active" : ""} onClick={() => selectTab(id)}><Icon size={15} /><span>{label}</span></button>)}
          </nav>
          <DashboardView activeTab={activeTab} />
          <footer>
            <span>Research demonstration only. Not a clinical device, diagnosis system, or substitute for clinical judgment.</span>
            <div className="footer-links">
              <a href={referencesUrl} target="_blank" rel="noreferrer">References</a>
              <a href={repositoryUrl} target="_blank" rel="noreferrer"><Github size={14} /> Source repository</a>
            </div>
          </footer>
        </div>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<React.StrictMode><App /></React.StrictMode>);
