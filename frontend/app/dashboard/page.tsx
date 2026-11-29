"use client";

import { useEffect, useMemo, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity, ArrowDownRight, ArrowUpRight, AudioLines, BarChart3, Check, ChevronDown,
  CircleHelp, Cpu, Gauge, GitBranch, LayoutGrid, Menu, Network, RadioTower,
  RefreshCw, ShieldCheck, Sparkles, TrainFront, Waves, X, Zap,
} from "lucide-react";
import { checkApiHealth, predictCrowd } from "@/lib/api";
import { predictionDefaults, project, type PredictionInput } from "@/lib/project-data";

type ViewKey = "overview" | "analytics" | "prediction" | "monitoring" | "infrastructure";

const navItems: { id: ViewKey; label: string; icon: typeof LayoutGrid; eyebrow: string; title: string; description: string }[] = [
  { id: "overview", label: "Overview", icon: LayoutGrid, eyebrow: "NETWORK OVERVIEW", title: "The pulse of your metro.", description: "A considered view of passenger movement, model health and the signals shaping the network." },
  { id: "analytics", label: "Crowd analytics", icon: BarChart3, eyebrow: "PASSENGER INTELLIGENCE", title: "See the patterns in motion.", description: "Explore how environmental and operational signals relate to hourly passenger entries." },
  { id: "prediction", label: "Prediction studio", icon: Sparkles, eyebrow: "MODEL INFERENCE", title: "Make the next hour visible.", description: "Shape a scenario and ask the registered regression model to estimate hourly entries." },
  { id: "monitoring", label: "Model observatory", icon: Activity, eyebrow: "MODEL OBSERVABILITY", title: "Know when the data shifts.", description: "Track feature drift, compare group-level error and review the retraining evidence." },
  { id: "infrastructure", label: "Infrastructure", icon: Network, eyebrow: "MLOPS SYSTEM MAP", title: "Every stage, connected.", description: "Follow the path from raw data to a served model and a monitored prediction." },
];

function formatNumber(value: number, digits = 0) {
  return new Intl.NumberFormat("en-IN", { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(value);
}

function GlassCard({ children, className = "", delay = 0 }: { children: ReactNode; className?: string; delay?: number }) {
  return <motion.section className={`glass-card ${className}`} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.48, delay, ease: [0.22, 1, 0.36, 1] }}>{children}</motion.section>;
}

function MetricPill({ label, value, note, icon: Icon, tone = "blue" }: { label: string; value: string; note: string; icon: typeof Activity; tone?: string }) {
  return (
    <div className={`metric-pill metric-${tone}`}>
      <span className="metric-icon"><Icon size={16} strokeWidth={1.8} /></span>
      <span className="metric-copy"><span className="metric-label">{label}</span><strong>{value}</strong><small>{note}</small></span>
    </div>
  );
}

function FlowVisual() {
  return (
    <div className="flow-visual">
      <div className="flow-grid-lines"><span /><span /><span /><span /></div>
      <svg viewBox="0 0 720 260" role="img" aria-label="Illustrative passenger flow curve" preserveAspectRatio="none">
        <defs>
          <linearGradient id="flowFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#6b9fd0" stopOpacity=".3" /><stop offset="100%" stopColor="#6b9fd0" stopOpacity="0" /></linearGradient>
          <linearGradient id="flowStroke" x1="0" x2="1"><stop offset="0%" stopColor="#9dbbd5" /><stop offset="55%" stopColor="#528dbd" /><stop offset="100%" stopColor="#7b9fd0" /></linearGradient>
        </defs>
        <path d="M0 208 C55 200 67 158 112 168 S180 220 220 154 S287 90 332 132 S399 176 443 112 S510 65 552 104 S636 72 720 28 L720 260 L0 260Z" fill="url(#flowFill)" />
        <path d="M0 208 C55 200 67 158 112 168 S180 220 220 154 S287 90 332 132 S399 176 443 112 S510 65 552 104 S636 72 720 28" fill="none" stroke="url(#flowStroke)" strokeWidth="3.2" strokeLinecap="round" />
        <circle cx="552" cy="104" r="8" fill="#fff" stroke="#548dbd" strokeWidth="3" />
        <circle cx="552" cy="104" r="15" fill="#548dbd" opacity=".12" />
      </svg>
      <div className="flow-axis"><span>06:00</span><span>09:00</span><span>12:00</span><span>15:00</span><span>18:00</span><span>21:00</span></div>
      <span className="flow-callout"><span className="callout-dot" /> Illustrative trend view</span>
    </div>
  );
}

function OverviewView({ setView, apiOnline }: { setView: (view: ViewKey) => void; apiOnline: boolean | null }) {
  return (
    <div className="view-stack">
      <div className="overview-intro-grid">
        <GlassCard className="movement-card" delay={0.04}>
          <div className="card-topline"><span className="eyebrow">CITY MOVEMENT INTELLIGENCE</span><span className="soft-tag"><Waves size={12} /> Hourly entries</span></div>
          <div className="movement-heading"><div><h2>Passenger flow,<br /><em>in perspective.</em></h2><p>Model-led insights for a network that never stands still.</p></div><div className="movement-glyph"><TrainFront size={34} strokeWidth={1.1} /></div></div>
          <FlowVisual />
          <div className="flow-footnote"><span>Network view</span><span>Conceptual visualization · connect live data to populate</span></div>
        </GlassCard>
        <div className="side-metrics">
          <MetricPill label="CHAMPION MODEL" value={`v${project.championVersion}`} note="Registered model version" icon={Cpu} tone="blue" />
          <MetricPill label="HOLDOUT VALIDATION" value={`${project.holdout.generated}/${project.holdout.records}`} note="Predictions generated" icon={ShieldCheck} tone="mint" />
          <MetricPill label="HIGHEST FEATURE DRIFT" value="3.337" note="Ticket price · PSI high" icon={Activity} tone="amber" />
          <div className="api-status-card"><div className="api-status-top"><span className="eyebrow">INFERENCE API</span><span className={`status-light ${apiOnline ? "is-online" : apiOnline === false ? "is-offline" : "is-checking"}`} /></div><strong>{apiOnline === null ? "Checking connection" : apiOnline ? "Service responding" : "Not connected"}</strong><span>{apiOnline ? "FastAPI /health returned status: ok" : "Start the FastAPI service to enable live predictions."}</span><button onClick={() => setView("prediction")} className="text-action">Open prediction studio <ArrowUpRight size={14} /></button></div>
        </div>
      </div>
      <div className="lower-overview-grid">
        <GlassCard className="line-card" delay={0.12}>
          <div className="section-heading"><div><span className="eyebrow">GROUP-WISE EVALUATION</span><h3>Where the model needs attention.</h3></div><button className="icon-button" aria-label="View analytics" onClick={() => setView("analytics")}><ArrowUpRight size={16} /></button></div>
          <div className="line-mae-list">{project.lineMae.map((item) => <div className="line-mae-row" key={item.line}><span className="line-swatch" style={{ background: item.color }} /><span className="line-name">{item.line}</span><div className="mae-track"><span style={{ width: `${(item.mae / 800) * 100}%`, background: item.color }} /></div><strong>{formatNumber(item.mae, 1)}</strong></div>)}</div>
          <div className="insight-note"><span className="insight-mark"><Sparkles size={14} /></span><span><strong>Blue Line has the highest recorded MAE.</strong> Group-wise error is a useful signal for targeted model review.</span></div>
        </GlassCard>
        <GlassCard className="drift-card" delay={0.18}>
          <div className="section-heading"><div><span className="eyebrow">DATA QUALITY SIGNAL</span><h3>Drift is a moving target.</h3></div><span className="severity-chip severity-high">1 high</span></div>
          <div className="drift-highlight"><div><span>Ticket price · PSI</span><strong>3.337</strong></div><span className="drift-alert"><Activity size={14} /> High drift</span></div>
          <p className="drift-description">Ticket price is the strongest distribution shift in the later-period monitoring report.</p>
          <button className="text-action" onClick={() => setView("monitoring")}>Explore model observatory <ArrowUpRight size={14} /></button>
        </GlassCard>
      </div>
    </div>
  );
}

function AnalyticsView() {
  return (
    <div className="view-stack">
      <div className="analytics-banner glass-card"><div><span className="eyebrow">PASSENGER INTELLIGENCE</span><h2>Read the network<br /><em>between the lines.</em></h2><p>The repository contains monitoring and evaluation outputs. Time-series passenger counts are not yet wired into this view, so the visual below focuses on verified group-level evaluation.</p></div><div className="banner-orbit"><div className="orbit-ring ring-a"/><div className="orbit-ring ring-b"/><div className="orbit-core"><TrainFront size={30}/></div><span className="orbit-node node-a"/><span className="orbit-node node-b"/><span className="orbit-node node-c"/></div></div>
      <GlassCard className="analytics-wide"><div className="section-heading"><div><span className="eyebrow">MAE BY METRO LINE</span><h3>Prediction error across the network</h3></div><span className="soft-tag">Lower is better</span></div><div className="analytics-bars">{project.lineMae.map((item, i) => <div className="analytics-bar-row" key={item.line}><div className="bar-row-label"><span className="line-swatch" style={{ background: item.color }} />{item.line}<strong>{formatNumber(item.mae, 2)}</strong></div><div className="analytics-bar-track"><motion.span initial={{ width: 0 }} animate={{ width: `${(item.mae / 800) * 100}%` }} transition={{ duration: 0.9, delay: i * 0.12 }} style={{ background: item.color }} /></div></div>)}</div><p className="chart-caption">Source: <code>reports/findings.yaml</code> · recorded group-wise MAE</p></GlassCard>
      <div className="analytics-stat-row"><MetricPill label="REFERENCE DATA" value="1,000" note="Cleaned training rows" icon={BarChart3}/><MetricPill label="LATER PERIOD" value="300" note="Monitoring rows" icon={Activity} tone="mint"/><MetricPill label="TARGET" value="Entries / hr" note="Supervised regression" icon={Gauge} tone="amber"/></div>
    </div>
  );
}

function PredictionView({ apiOnline }: { apiOnline: boolean | null }) {
  const [form, setForm] = useState<PredictionInput>({ ...predictionDefaults });
  const [result, setResult] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const update = <K extends keyof PredictionInput>(key: K, value: PredictionInput[K]) => setForm((current) => ({ ...current, [key]: value }));
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setLoading(true); setError(""); setResult(null);
    try { const response = await predictCrowd(form); setResult(response.predicted_entries_per_hour); }
    catch (err) { setError(err instanceof Error ? err.message : "Prediction failed. Check the API connection."); }
    finally { setLoading(false); }
  }
  return (
    <div className="prediction-layout">
      <GlassCard className="prediction-form-card" delay={0.04}>
        <div className="section-heading"><div><span className="eyebrow">SCENARIO INPUT</span><h3>Set the conditions.</h3><p>All fields follow the existing FastAPI Pydantic request schema.</p></div><span className="soft-tag"><Sparkles size={12}/> Live inference</span></div>
        <form onSubmit={submit} className="prediction-form">
          <label className="field-label">Metro line<select value={form.line} onChange={(e) => update("line", e.target.value as PredictionInput["line"])}><option>Blue Line</option><option>Red Line</option><option>Yellow Line</option></select></label>
          <label className="field-label">Day type<select value={form.day_type} onChange={(e) => update("day_type", e.target.value as PredictionInput["day_type"])}><option value="weekday">Weekday</option><option value="weekend">Weekend</option><option value="holiday">Holiday</option></select></label>
          <label className="field-label">Hour (0–23)<input type="number" min="0" max="23" value={form.hour} onChange={(e) => update("hour", Number(e.target.value))} required /></label>
          <label className="field-label">Nearby offices<input type="number" min="0" value={form.nearby_offices} onChange={(e) => update("nearby_offices", Number(e.target.value))} required /></label>
          <label className="field-label">Temperature (°C)<input type="number" min="0" step="0.1" value={form.temp_c} onChange={(e) => update("temp_c", Number(e.target.value))} required /></label>
          <label className="field-label">Rainfall (mm)<input type="number" min="0" step="0.1" value={form.rain_mm} onChange={(e) => update("rain_mm", Number(e.target.value))} required /></label>
          <label className="field-label">Feeder buses<input type="number" min="0" value={form.feeder_buses} onChange={(e) => update("feeder_buses", Number(e.target.value))} required /></label>
          <label className="field-label">Ticket price (₹)<input type="number" min="0" max="95" value={form.ticket_price_rs} onChange={(e) => update("ticket_price_rs", Number(e.target.value))} required /></label>
          <div className="form-footer"><span><span className={`status-light ${apiOnline ? "is-online" : "is-offline"}`} />{apiOnline ? "API available" : "API connection required"}</span><button className="primary-action" type="submit" disabled={loading || !apiOnline}>{loading ? <><RefreshCw size={15} className="spin"/> Predicting</> : <>Predict crowd <ArrowUpRight size={15}/></>}</button></div>
        </form>
        {error && <div className="form-error" role="alert">{error}</div>}
      </GlassCard>
      <GlassCard className="prediction-result-card" delay={0.12}>
        <div className="result-top"><span className="eyebrow">MODEL RESPONSE</span><span className="model-version"><Cpu size={12}/> Champion v{project.championVersion}</span></div>
        <div className="result-stage"><div className="result-aura"/><div className="result-icon"><Waves size={27}/></div><span className="result-label">PREDICTED HOURLY ENTRIES</span><AnimatePresence mode="wait"><motion.strong key={result === null ? "empty" : result} initial={{ opacity: 0, y: 10, filter: "blur(8px)" }} animate={{ opacity: 1, y: 0, filter: "blur(0px)" }} exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.35 }}>{result === null ? "— — —" : formatNumber(result, 0)}</motion.strong></AnimatePresence><span className="result-unit">passengers / hour</span></div>
        <div className="result-context"><span>Prediction status</span><strong>{result === null ? "Awaiting scenario" : "Response received"}</strong></div><div className="result-context"><span>Selected line</span><strong>{form.line}</strong></div><div className="result-context"><span>Selected time</span><strong>{String(form.hour).padStart(2, "0")}:00</strong></div>
        <div className="result-disclaimer"><ShieldCheck size={15}/><span>Result is returned by the registered project API. No synthetic prediction is shown when the service is offline.</span></div>
      </GlassCard>
    </div>
  );
}

function MonitoringView() {
  return (
    <div className="view-stack">
      <div className="monitoring-summary"><div className="monitoring-summary-copy"><span className="eyebrow">MODEL OBSERVATORY</span><h2>Signals worth<br /><em>paying attention to.</em></h2><p>Population Stability Index values from the repository's later-period drift report.</p></div><div className="monitoring-big-stat"><span>HIGHEST PSI</span><strong>3.337</strong><small>Ticket price · High</small></div></div>
      <GlassCard className="drift-table-card"><div className="section-heading"><div><span className="eyebrow">FEATURE DISTRIBUTION</span><h3>Population Stability Index</h3></div><span className="soft-tag">Train vs later period</span></div><div className="drift-list">{project.drift.map((item, i) => <div className="drift-row" key={item.key}><div className="drift-name"><span className={`drift-index drift-index-${item.severity.toLowerCase()}`}>0{i + 1}</span><div><strong>{item.label}</strong><small>{item.key}</small></div></div><div className="drift-meter"><span style={{ width: `${Math.min(item.psi / 3.5 * 100, 100)}%` }} className={`meter-${item.severity.toLowerCase()}`} /></div><strong className="drift-value">{item.psi.toFixed(3)}</strong><span className={`severity-chip severity-${item.severity.toLowerCase()}`}>{item.severity}</span></div>)}</div><p className="chart-caption">PSI interpretation follows the severity labels recorded in <code>drift_report.json</code>.</p></GlassCard>
      <div className="monitoring-bottom-grid"><GlassCard><span className="eyebrow">RETRAINING EVIDENCE</span><h3>Later-period performance degraded.</h3><div className="comparison-numbers"><div><small>Original test MAE</small><strong>{formatNumber(project.retraining.originalTestMae, 1)}</strong></div><ArrowDownRight size={20}/><div><small>Later dataset MAE</small><strong className="text-warning">{formatNumber(project.retraining.laterMae, 1)}</strong></div></div><div className="decision-banner"><Activity size={15}/><span><strong>Retraining recommended</strong><small>Recorded decision: {project.retraining.decision}</small></span></div></GlassCard><GlassCard><span className="eyebrow">CANDIDATE VALIDATION</span><h3>Candidate showed lower MAE.</h3><div className="candidate-improvement"><strong>−44.85%</strong><span>MAE improvement on validation set</span></div><div className="candidate-compare"><span>Champion validation MAE <strong>{formatNumber(project.candidate.championMae, 2)}</strong></span><span>Candidate validation MAE <strong>{formatNumber(project.candidate.candidateMae, 2)}</strong></span></div><div className="decision-caveat">Candidate validation report records <strong>champion alias unchanged</strong>. Do not interpret this as a completed production promotion.</div></GlassCard></div>
    </div>
  );
}

function InfrastructureView() {
  const stages = [
    { title: "Data sources", subtitle: "train · later · holdout", icon: BarChart3, state: "Tracked inputs" },
    { title: "Data preparation", subtitle: "Audit · clean · preprocess", icon: Waves, state: "Pipeline code" },
    { title: "Model training", subtitle: "Regression · evaluation", icon: Cpu, state: "MLflow experiment" },
    { title: "Model registry", subtitle: "Champion · version 8", icon: GitBranch, state: "Registered model" },
    { title: "Inference API", subtitle: "FastAPI · Pydantic", icon: Zap, state: "POST /predict" },
    { title: "Container runtime", subtitle: "Docker · mp197-api:1.0", icon: RadioTower, state: "Container image" },
    { title: "Orchestration", subtitle: "Kubernetes · 4 replicas", icon: Network, state: "Deployment + service" },
    { title: "Observability", subtitle: "PSI · MAE · retraining", icon: Activity, state: "Monitoring reports" },
  ];
  return (
    <div className="view-stack"><div className="infra-intro"><span className="eyebrow">END-TO-END MLOPS</span><h2>From raw signal<br /><em>to informed action.</em></h2><p>A map of the workflow documented in the MP197 repository.</p></div><div className="pipeline-map">{stages.map((stage, i) => <motion.div key={stage.title} className="pipeline-stage" initial={{ opacity: 0, x: i % 2 ? 16 : -16 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.055, duration: 0.4 }}><div className="pipeline-index">{String(i + 1).padStart(2, "0")}</div><div className="pipeline-icon"><stage.icon size={19}/></div><div className="pipeline-copy"><strong>{stage.title}</strong><span>{stage.subtitle}</span></div><span className="pipeline-state"><Check size={12}/>{stage.state}</span>{i !== stages.length - 1 && <span className="pipeline-connector"/>}</motion.div>)}</div><div className="infra-footnote"><ShieldCheck size={16}/><span>Architecture reflects the repository handover. Runtime health is only confirmed when the service and cluster are actually reachable.</span></div></div>
  );
}

export default function DashboardPage() {
  const [activeView, setActiveView] = useState<ViewKey>("overview");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const activeItem = useMemo(() => navItems.find((item) => item.id === activeView)!, [activeView]);

  useEffect(() => {
    const controller = new AbortController();
    checkApiHealth(controller.signal).then(setApiOnline);
    const interval = window.setInterval(() => checkApiHealth().then(setApiOnline), 30000);
    return () => { controller.abort(); window.clearInterval(interval); };
  }, []);

  function selectView(view: ViewKey) { setActiveView(view); setMobileNavOpen(false); }

  return (
    <main className="dashboard-shell">
      <div className="dashboard-atmosphere" />
      <header className="dashboard-topbar glass-nav-light">
        <a href="/" className="brand brand-on-light"><span className="brand-mark"><AudioLines size={17}/></span><span>metro<span className="brand-light">pulse</span></span></a>
        <div className="topbar-center"><span className="topbar-dot"/> MP197 <span className="topbar-slash">/</span> METRO CROWD INTELLIGENCE</div>
        <div className="topbar-actions"><span className={`connection-chip ${apiOnline ? "connected" : "disconnected"}`}><span className="status-light"/>{apiOnline ? "API connected" : apiOnline === null ? "Checking API" : "API offline"}</span><button className="topbar-icon" aria-label="Help"><CircleHelp size={17}/></button><button className="mobile-menu-button" aria-label="Toggle navigation" onClick={() => setMobileNavOpen(!mobileNavOpen)}>{mobileNavOpen ? <X size={19}/> : <Menu size={19}/>}</button></div>
      </header>

      <div className="dashboard-layout">
        <aside className={`floating-rail ${mobileNavOpen ? "rail-open" : ""}`}>
          <div className="rail-label">WORKSPACE</div>
          <nav className="rail-nav" aria-label="Dashboard sections">{navItems.map((item) => <button key={item.id} className={`rail-link ${activeView === item.id ? "active" : ""}`} onClick={() => selectView(item.id)}><span className="rail-link-icon"><item.icon size={17} strokeWidth={1.8}/></span><span>{item.label}</span>{activeView === item.id && <span className="rail-active-dot"/>}</button>)}</nav>
          <div className="rail-bottom"><div className="rail-project-mark">G2</div><div><strong>Group G242</strong><span>Problem MP197</span></div><ChevronDown size={14}/></div>
        </aside>

        <section className="dashboard-main">
          <div className="dashboard-heading"><div><div className="breadcrumb"><span>MetroPulse</span><span>/</span><strong>{activeItem.label}</strong></div><span className="eyebrow page-eyebrow">{activeItem.eyebrow}</span><h1>{activeItem.title}</h1><p>{activeItem.description}</p></div><div className="heading-date"><span className="date-mark"><Activity size={15}/></span><span><strong>MP197</strong><small>Group G242 · Batch 54</small></span></div></div>
          <AnimatePresence mode="wait"><motion.div key={activeView} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.24 }}>{activeView === "overview" && <OverviewView setView={selectView} apiOnline={apiOnline} />}{activeView === "analytics" && <AnalyticsView/>}{activeView === "prediction" && <PredictionView apiOnline={apiOnline} />}{activeView === "monitoring" && <MonitoringView/>}{activeView === "infrastructure" && <InfrastructureView/>}</motion.div></AnimatePresence>
          <footer className="dashboard-footer"><span>METROPULSE AI <span>·</span> MP197</span><span>INTELLIGENCE, IN MOTION.</span><a href="https://github.com/ShivamKapoor-py/G242-MP197-MLOps" target="_blank" rel="noreferrer">View repository <ArrowUpRight size={12}/></a></footer>
        </section>
      </div>
      <div className="dashboard-bottom-glow" />
    </main>
  );
}
