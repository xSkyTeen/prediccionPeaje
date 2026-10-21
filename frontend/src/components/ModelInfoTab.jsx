import React from 'react'
import { motion } from 'framer-motion'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ScatterChart,
  Scatter,
  ReferenceLine,
  Cell,
} from 'recharts'
import { Award, Cpu, Database, Sliders, CheckCircle2, Layers, TrendingUp, ShieldCheck } from 'lucide-react'
import { AnimatedNumber } from './TrafficAnimations'
import { SPRING_PHYSICS } from './SpringControl'

export default function ModelInfoTab({ modelInfo, t }) {
  if (!modelInfo) {
    return <div className="card">Loading model metadata…</div>
  }

  const mt = t.modelTab
  const { metrics, dataset, best_params, features, benchmarks = [], test_scatter = [] } = modelInfo
  const maxScatter = test_scatter.reduce((m, p) => Math.max(m, p.actual, p.predicted), 300000)

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={SPRING_PHYSICS}
      style={{ display: 'flex', flexDirection: 'column', gap: 18 }}
    >
      {/* Model Identity Banner */}
      <div className="card card-glow-cyan">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <span className="brand-badge">{mt.badge}</span>
              <span className="mono" style={{ fontSize: '0.8rem', color: '#386b68' }}>
                {mt.version}: <strong style={{ color: '#072a28' }}>{modelInfo.version}</strong>
              </span>
              <span className="mono" style={{ fontSize: '0.8rem', color: '#386b68' }}>
                {mt.trained}: <strong style={{ color: '#072a28' }}>{new Date(modelInfo.trained_at).toLocaleString()}</strong>
              </span>
            </div>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 800, color: '#072a28', marginTop: 8 }}>
              {modelInfo.algorithm || 'HistGradientBoostingRegressor (scikit-learn Pipeline)'}
            </h2>
            <p style={{ fontSize: '0.84rem', color: '#386b68', marginTop: 4 }}>
              {dataset.source} · {modelInfo.validation}
            </p>
          </div>
          <div className="status-pill">
            <CheckCircle2 size={15} />
            <span>+{modelInfo.improvement_vs_baseline_pct}% {mt.vsBaseline}</span>
          </div>
        </div>
      </div>

      {/* Top 4 Evaluation Metric Cards */}
      <div className="kpi-grid" style={{ marginBottom: 0 }}>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.r2Title}</span>
            <Award size={15} color="#0d847d" />
          </div>
          <div className="kpi-value" style={{ color: '#0d847d' }}>
            <AnimatedNumber value={metrics.R2 * 100} decimals={2} suffix="%" />
          </div>
          <div className="kpi-foot">
            <span>{mt.r2Foot}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.mapeTitle}</span>
            <TrendingUp size={15} color="#14a39b" />
          </div>
          <div className="kpi-value" style={{ color: '#084c48' }}>
            <AnimatedNumber value={metrics['MAPE_%']} decimals={2} suffix="%" />
          </div>
          <div className="kpi-foot">
            <span>{mt.mapeFoot}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.rmseTitle}</span>
            <ShieldCheck size={15} color="#0d847d" />
          </div>
          <div className="kpi-value" style={{ color: '#072a28' }}>
            <AnimatedNumber value={Math.round(metrics.RMSE)} />
          </div>
          <div className="kpi-foot">
            <span className="badge-up">-{modelInfo.improvement_vs_baseline_pct}% {mt.errorRed}</span>
            <span>LAG_12: {Math.round(modelInfo.baseline_rmse).toLocaleString()}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.maeTitle}</span>
            <Cpu size={15} color="#b45309" />
          </div>
          <div className="kpi-value" style={{ color: '#b45309' }}>
            <AnimatedNumber value={Math.round(metrics.MAE)} />
          </div>
          <div className="kpi-foot">
            <span>{mt.cvFoot}: {Math.round(metrics.CV_RMSE).toLocaleString()}</span>
          </div>
        </div>
      </div>

      {/* Charts Row: Benchmark Comparison + Actual vs Predicted Scatter */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <Award size={18} color="#0d847d" />
                <span>{mt.benchChartTitle}</span>
              </div>
              <div className="card-subtitle">
                {mt.benchChartSub.replace('{rows}', dataset.test_rows)}
              </div>
            </div>
          </div>
          <div style={{ height: 270 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={benchmarks} margin={{ top: 10, right: 16, left: 8, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.14)" />
                <XAxis
                  dataKey="model"
                  tick={{ fill: '#386b68', fontSize: 11, fontWeight: 600 }}
                  tickFormatter={(v) => v.split(' ')[0]}
                />
                <YAxis tick={{ fill: '#386b68', fontSize: 11 }} tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`} />
                <Tooltip
                  contentStyle={{ background: '#faffff', border: '1px solid #5cd6ce', borderRadius: 10, color: '#072a28' }}
                  formatter={(v) => [Number(v).toLocaleString() + ` ${t.vehiclesUnit}`, '']}
                />
                <Bar dataKey="RMSE" name="Test RMSE" radius={[6, 6, 0, 0]}>
                  {benchmarks.map((b, i) => (
                    <Cell key={i} fill={b.selected ? '#0d847d' : '#99e6df'} />
                  ))}
                </Bar>
                <Bar dataKey="MAE" name="Test MAE" radius={[6, 6, 0, 0]}>
                  {benchmarks.map((b, i) => (
                    <Cell key={i} fill={b.selected ? '#2bb5ad' : '#c4f3ee'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <TrendingUp size={18} color="#0d847d" />
                <span>{mt.scatterTitle}</span>
              </div>
              <div className="card-subtitle">{mt.scatterSub}</div>
            </div>
          </div>
          <div style={{ height: 270 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, left: 10, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.14)" />
                <XAxis
                  type="number"
                  dataKey="actual"
                  name="Actual Flow"
                  domain={[0, maxScatter]}
                  tick={{ fill: '#386b68', fontSize: 11 }}
                  tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`}
                />
                <YAxis
                  type="number"
                  dataKey="predicted"
                  name="Predicted Flow"
                  domain={[0, maxScatter]}
                  tick={{ fill: '#386b68', fontSize: 11 }}
                  tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`}
                />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null
                    const d = payload[0].payload
                    return (
                      <div
                        style={{
                          background: '#faffff',
                          border: '1px solid #2bb5ad',
                          borderRadius: 10,
                          padding: '8px 12px',
                          fontSize: '0.78rem',
                          color: '#072a28',
                          boxShadow: '0 6px 18px rgba(7,42,40,0.12)',
                        }}
                      >
                        <div style={{ fontWeight: 700, color: '#0d847d' }}>
                          {d.toll} ({d.period})
                        </div>
                        <div>Actual: {d.actual.toLocaleString()} veh</div>
                        <div>Predicted: {d.predicted.toLocaleString()} veh</div>
                      </div>
                    )
                  }}
                />
                <ReferenceLine
                  segment={[
                    { x: 0, y: 0 },
                    { x: maxScatter, y: maxScatter },
                  ]}
                  stroke="#be123c"
                  strokeDasharray="5 5"
                  strokeWidth={1.6}
                />
                <Scatter data={test_scatter} fill="#0d847d" fillOpacity={0.72} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Benchmark Comparison Table */}
      <div className="card">
        <div className="card-header">
          <div className="card-title">
            <Layers size={18} color="#0d847d" />
            <span>{mt.tableTitle}</span>
          </div>
          <span className="brand-badge">{mt.tableBadge}</span>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>{mt.colCandidate}</th>
                <th>{mt.colCvRmse}</th>
                <th>{mt.colTestRmse}</th>
                <th>{mt.colTestMae}</th>
                <th>{mt.colTestMape}</th>
                <th>{mt.colTestR2}</th>
                <th>{mt.colVsBase}</th>
              </tr>
            </thead>
            <tbody>
              {benchmarks.map((b) => (
                <tr key={b.model} className={b.selected ? 'highlight-row' : ''}>
                  <td style={{ fontWeight: b.selected ? 700 : 500 }}>
                    {b.model} {b.selected && <span className="brand-badge" style={{ marginLeft: 6 }}>{mt.activeTag}</span>}
                  </td>
                  <td className="mono">{b.CV_RMSE ? b.CV_RMSE.toLocaleString() : '—'}</td>
                  <td className="mono" style={{ fontWeight: 700 }}>{b.RMSE.toLocaleString()}</td>
                  <td className="mono">{b.MAE.toLocaleString()}</td>
                  <td className="mono">{b.MAPE_pct.toFixed(2)}%</td>
                  <td className="mono">{(b.R2 * 100).toFixed(2)}%</td>
                  <td>
                    <span className={b.improvement_pct >= 0 ? 'badge-up' : 'badge-down'}>
                      {b.improvement_pct >= 0 ? `+${b.improvement_pct}%` : `${b.improvement_pct}%`}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Hyperparameters + Dataset Specs + Feature Schema */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Sliders size={18} color="#0d847d" />
              <span>{mt.hyperTitle}</span>
            </div>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 16 }}>
            {Object.entries(best_params).map(([k, v]) => (
              <div key={k} className="feature-chip-card">
                <div className="feature-chip-name">{k}</div>
                <div className="feature-chip-val">{v}</div>
                <div className="feature-chip-desc">{mt.optSub}</div>
              </div>
            ))}
          </div>

          <div className="card-title" style={{ marginBottom: 10, fontSize: '0.88rem' }}>
            <Database size={16} color="#0d847d" />
            <span>{mt.partitionTitle}</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10 }}>
            <div className="feature-chip-card">
              <div className="feature-chip-name">{mt.timeSpan}</div>
              <div className="feature-chip-val" style={{ fontSize: '0.88rem' }}>{dataset.from} → {dataset.to}</div>
              <div className="feature-chip-desc">{dataset.rows_raw.toLocaleString()} {mt.consolidatedRows}</div>
            </div>
            <div className="feature-chip-card">
              <div className="feature-chip-name">{mt.trainTestSplit}</div>
              <div className="feature-chip-val" style={{ fontSize: '0.88rem' }}>
                {dataset.train_rows?.toLocaleString()} / {dataset.test_rows?.toLocaleString()}
              </div>
              <div className="feature-chip-desc">{mt.temporalCutoff}</div>
            </div>
            <div className="feature-chip-card">
              <div className="feature-chip-name">{mt.activeCoverage}</div>
              <div className="feature-chip-val" style={{ fontSize: '0.88rem' }}>
                {dataset.tolls_active} / {dataset.tolls_total} {mt.tollsWord}
              </div>
              <div className="feature-chip-desc">{dataset.departments} {mt.regionsWord}</div>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Cpu size={18} color="#0d847d" />
              <span>{mt.featSchemaTitle}</span>
            </div>
          </div>
          <div style={{ maxHeight: 330, overflowY: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>{mt.colFeature}</th>
                  <th>{mt.colTransformer}</th>
                  <th>{mt.colMeaning}</th>
                </tr>
              </thead>
              <tbody>
                {features.map((f) => (
                  <tr key={f.name}>
                    <td className="mono" style={{ color: '#0d847d', fontWeight: 700 }}>{f.name}</td>
                    <td style={{ fontSize: '0.76rem', color: '#1e4e4b', fontWeight: 600 }}>{f.kind}</td>
                    <td style={{ fontSize: '0.79rem', color: '#386b68' }}>{f.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </motion.div>
  )
}
