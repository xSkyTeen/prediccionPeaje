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
  Cell,
} from 'recharts'
import {
  Award,
  Cpu,
  Database,
  Sliders,
  CheckCircle2,
  Layers,
  ShieldAlert,
  Compass,
} from 'lucide-react'
import { AnimatedNumber } from './TrafficAnimations'
import { SPRING_PHYSICS } from './SpringControl'

export default function ModelInfoTab({ modelInfo, lang, t }) {
  if (!modelInfo) {
    return <div className="card">Loading unsupervised model metadata…</div>
  }

  const mt = t.modelTab
  const {
    metrics = {},
    dataset = {},
    best_params = {},
    features = [],
    clustering_benchmarks = [],
    anomaly_benchmarks = [],
    clusters = [],
  } = modelInfo

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={SPRING_PHYSICS}
      style={{ display: 'flex', flexDirection: 'column', gap: 18 }}
    >
      {/* Model Identity Banner */}
      <div className="card card-glow-cyan">
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'flex-start',
            flexWrap: 'wrap',
            gap: 14,
          }}
        >
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <span className="brand-badge">{mt.badge}</span>
              <span className="mono" style={{ fontSize: '0.8rem', color: '#386b68' }}>
                {mt.version}: <strong style={{ color: '#072a28' }}>{modelInfo.version}</strong>
              </span>
              <span className="mono" style={{ fontSize: '0.8rem', color: '#386b68' }}>
                {mt.trained}:{' '}
                <strong style={{ color: '#072a28' }}>
                  {new Date(modelInfo.trained_at).toLocaleString()}
                </strong>
              </span>
            </div>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 800, color: '#072a28', marginTop: 8 }}>
              {modelInfo.algorithm}
            </h2>
            <p style={{ fontSize: '0.84rem', color: '#386b68', marginTop: 4 }}>
              {dataset.source} · {modelInfo.validation}
            </p>
          </div>
          <div className="status-pill">
            <CheckCircle2 size={15} />
            <span>
              {mt.pcaVarBadge}: {modelInfo.pca_explained_variance_pct}% (2D)
            </span>
          </div>
        </div>
      </div>

      {/* Top 4 Unsupervised Evaluation Metric Cards */}
      <div className="kpi-grid" style={{ marginBottom: 0 }}>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.silTitle}</span>
            <Award size={15} color="#0d847d" />
          </div>
          <div className="kpi-value" style={{ color: '#0d847d' }}>
            <AnimatedNumber value={metrics.silhouette_score || 0} decimals={4} />
          </div>
          <div className="kpi-foot">
            <span>{mt.silFoot}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.dbTitle}</span>
            <Compass size={15} color="#14a39b" />
          </div>
          <div className="kpi-value" style={{ color: '#084c48' }}>
            <AnimatedNumber value={metrics.davies_bouldin_index || 0} decimals={4} />
          </div>
          <div className="kpi-foot">
            <span>{mt.dbFoot.replace('{ch}', metrics.calinski_harabasz_index ?? '—')}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.sepTitle}</span>
            <ShieldAlert size={15} color="#0d847d" />
          </div>
          <div className="kpi-value" style={{ color: '#072a28' }}>
            <AnimatedNumber value={metrics.separation_ratio || 0} decimals={2} suffix="x" />
          </div>
          <div className="kpi-foot">
            <span>{mt.sepFoot.replace('{rate}', metrics.anomaly_rate_pct ?? 0)}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.covidTitle}</span>
            <Cpu size={15} color="#b45309" />
          </div>
          <div className="kpi-value" style={{ color: '#b45309' }}>
            <AnimatedNumber value={metrics.covid_apr2020_recall_pct || 0} decimals={1} suffix="%" />
          </div>
          <div className="kpi-foot">
            <span>{mt.covidFoot}</span>
          </div>
        </div>
      </div>

      {/* Discovered 4 Operational Cluster Cards */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <Compass size={18} color="#0d847d" />
              <span>{mt.clusterCardsTitle}</span>
            </div>
            <div className="card-subtitle">{mt.clusterCardsSub}</div>
          </div>
        </div>
        <div className="kpi-grid" style={{ marginBottom: 0 }}>
          {clusters.map((cl) => (
            <div
              key={cl.cluster_id}
              className="kpi-card"
              style={{ borderColor: cl.color, background: '#ecf9f8' }}
            >
              <div className="kpi-label">
                <span style={{ color: cl.color }}>Cluster C{cl.cluster_id}</span>
                <span className="brand-badge">{cl.count} tolls</span>
              </div>
              <div style={{ fontWeight: 800, fontSize: '0.96rem', color: '#072a28', marginTop: 6 }}>
                {lang === 'es' ? cl.name_es : cl.name_en}
              </div>
              <div className="mono" style={{ fontSize: '0.78rem', color: '#1e4e4b', marginTop: 8 }}>
                Median: <strong>{cl.median_flow.toLocaleString()}</strong> veh/mo
                <br />
                Heavy: <strong>{cl.avg_heavy_ratio_pct}%</strong> · Seasonality:{' '}
                <strong>{cl.avg_seasonality_idx}x</strong>
              </div>
              <div style={{ fontSize: '0.71rem', color: '#386b68', marginTop: 6 }}>
                {cl.sample_tolls.join(', ')}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Clustering Benchmarks Chart & Table */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <Award size={18} color="#0d847d" />
                <span>{mt.benchChartTitle}</span>
              </div>
              <div className="card-subtitle">{mt.benchChartSub}</div>
            </div>
          </div>
          <div style={{ height: 270 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={clustering_benchmarks} margin={{ top: 10, right: 16, left: 4, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.14)" />
                <XAxis
                  dataKey="model"
                  tick={{ fill: '#386b68', fontSize: 10, fontWeight: 600 }}
                  tickFormatter={(v) => v.replace(' (', '\n(').split('\n')[0]}
                />
                <YAxis tick={{ fill: '#386b68', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: '#faffff',
                    border: '1px solid #5cd6ce',
                    borderRadius: 10,
                    color: '#072a28',
                  }}
                />
                <Bar dataKey="silhouette_score" name="Silhouette Score ↑" radius={[6, 6, 0, 0]}>
                  {clustering_benchmarks.map((b, i) => (
                    <Cell key={i} fill={b.selected ? '#0d847d' : '#5cd6ce'} />
                  ))}
                </Bar>
                <Bar dataKey="davies_bouldin_index" name="Davies-Bouldin ↓" radius={[6, 6, 0, 0]}>
                  {clustering_benchmarks.map((b, i) => (
                    <Cell key={i} fill={b.selected ? '#b45309' : '#fde68a'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Layers size={18} color="#0d847d" />
              <span>Clustering Benchmark Table</span>
            </div>
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>{mt.colModel}</th>
                  <th>{mt.colK}</th>
                  <th>{mt.colSil}</th>
                  <th>{mt.colDb}</th>
                  <th>{mt.colCh}</th>
                </tr>
              </thead>
              <tbody>
                {clustering_benchmarks.map((b) => (
                  <tr key={b.model} className={b.selected ? 'highlight-row' : ''}>
                    <td style={{ fontWeight: b.selected ? 700 : 500 }}>
                      {b.model}{' '}
                      {b.selected && (
                        <span className="brand-badge" style={{ marginLeft: 4 }}>
                          {mt.activeTag}
                        </span>
                      )}
                    </td>
                    <td className="mono">{b.k}</td>
                    <td className="mono" style={{ fontWeight: 700, color: '#0d847d' }}>
                      {b.silhouette_score.toFixed(4)}
                    </td>
                    <td className="mono">{b.davies_bouldin_index.toFixed(4)}</td>
                    <td className="mono">{b.calinski_harabasz_index.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Anomaly Detection Benchmarks */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <ShieldAlert size={18} color="#0d847d" />
              <span>{mt.anomBenchTitle}</span>
            </div>
            <div className="card-subtitle">{mt.anomBenchSub}</div>
          </div>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>{mt.colModel}</th>
                <th>{mt.colRate}</th>
                <th>{mt.col12mRate}</th>
                <th>{mt.colSep}</th>
                <th>{mt.colCovid}</th>
              </tr>
            </thead>
            <tbody>
              {anomaly_benchmarks.map((b) => (
                <tr key={b.model} className={b.selected ? 'highlight-row' : ''}>
                  <td style={{ fontWeight: b.selected ? 700 : 500 }}>
                    {b.model}{' '}
                    {b.selected && (
                      <span className="brand-badge" style={{ marginLeft: 6 }}>
                        {mt.activeTag}
                      </span>
                    )}
                  </td>
                  <td className="mono">{b.anomaly_rate_pct}%</td>
                  <td className="mono">{b.recent_12m_anomaly_rate_pct}%</td>
                  <td className="mono" style={{ fontWeight: 700, color: '#0d847d' }}>
                    {b.separation_ratio}x
                  </td>
                  <td>
                    <span className={b.covid_apr2020_recall_pct >= 50 ? 'badge-up' : 'badge-down'}>
                      {b.covid_apr2020_recall_pct}%
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Hyperparameters + Dataset Specs + 9 Feature Schema */}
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
                <div className="feature-chip-val">{String(v)}</div>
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
              <div className="feature-chip-val" style={{ fontSize: '0.88rem' }}>
                {dataset.from} → {dataset.to}
              </div>
              <div className="feature-chip-desc">
                {dataset.rows_raw?.toLocaleString()} {mt.consolidatedRows}
              </div>
            </div>
            <div className="feature-chip-card">
              <div className="feature-chip-name">{mt.evalSplit}</div>
              <div className="feature-chip-val" style={{ fontSize: '0.88rem' }}>
                {dataset.baseline_rows?.toLocaleString()} / {dataset.eval_rows?.toLocaleString()}
              </div>
              <div className="feature-chip-desc">
                12M Eval: {dataset.eval_from} → {dataset.eval_to}
              </div>
            </div>
            <div className="feature-chip-card">
              <div className="feature-chip-name">{mt.activeCoverage}</div>
              <div className="feature-chip-val" style={{ fontSize: '0.88rem' }}>
                {dataset.tolls_active} / {dataset.tolls_total} {mt.tollsWord}
              </div>
              <div className="feature-chip-desc">
                {dataset.departments} {mt.regionsWord}
              </div>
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
          <div style={{ maxHeight: 350, overflowY: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>{mt.colFeature}</th>
                  <th>{mt.colBranch}</th>
                  <th>{mt.colMeaning}</th>
                </tr>
              </thead>
              <tbody>
                {features.map((f) => (
                  <tr key={f.name}>
                    <td className="mono" style={{ color: '#0d847d', fontWeight: 700 }}>
                      {f.name}
                    </td>
                    <td style={{ fontSize: '0.75rem', color: '#1e4e4b', fontWeight: 600 }}>
                      {f.branch}
                    </td>
                    <td style={{ fontSize: '0.78rem', color: '#386b68' }}>{f.description}</td>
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
