import React, { useState } from 'react'
import { motion } from 'framer-motion'
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts'
import {
  Activity,
  ShieldCheck,
  AlertTriangle,
  RefreshCw,
  Server,
  Clock,
  Sliders,
  CheckCircle2,
  Radio,
} from 'lucide-react'
import { AnimatedNumber } from './TrafficAnimations'
import { SpringButton, SPRING_PHYSICS } from './SpringControl'

export default function MonitoringTab({ monitoring, health, onRefresh, isRefreshing, t }) {
  const [simShiftPct, setSimShiftPct] = useState(0)

  if (!monitoring) {
    return <div className="card">Loading MLOps monitoring telemetry…</div>
  }

  const mt = t.monTab
  const { drift = [], drift_thresholds, performance, data_freshness, service = {} } = monitoring

  const simulatedDrift = drift.map((d) => {
    const addedPsi = simShiftPct === 0 ? 0 : Math.pow(simShiftPct / 100, 1.55) * 1.45
    const psi = Number((d.psi + addedPsi).toFixed(4))
    const status =
      psi < drift_thresholds.stable ? 'stable' : psi < drift_thresholds.moderate ? 'moderate' : 'drift'
    const curMean = Math.round(d.cur_mean * (1 + simShiftPct / 100))
    const shiftPct = Number((((curMean - d.ref_mean) / d.ref_mean) * 100).toFixed(1))
    return { ...d, psi, status, cur_mean: curMean, shift_pct: shiftPct }
  })

  const hasCriticalDrift = simulatedDrift.some((d) => d.status === 'drift')
  const hasModerateDrift = simulatedDrift.some((d) => d.status === 'moderate')

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={SPRING_PHYSICS}
      style={{ display: 'flex', flexDirection: 'column', gap: 18 }}
    >
      {/* Top Health & Drift Decision Banner */}
      <div className={`card ${hasCriticalDrift ? 'card-glow-amber' : 'card-glow-cyan'}`}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 14 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <div
              className="brand-icon"
              style={{
                color: hasCriticalDrift ? '#b45309' : '#0d847d',
                borderColor: hasCriticalDrift ? '#f59e0b' : '#5cd6ce',
                background: hasCriticalDrift ? '#fef3c7' : undefined,
              }}
            >
              {hasCriticalDrift ? <AlertTriangle size={22} /> : <ShieldCheck size={22} />}
            </div>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <span className={`status-pill ${hasCriticalDrift ? 'warn' : ''}`}>
                  <span className="pulse-dot" style={{ background: hasCriticalDrift ? '#d97706' : '#0d9488' }} />
                  {hasCriticalDrift
                    ? mt.driftAlert
                    : hasModerateDrift
                    ? mt.modWatch
                    : mt.healthyBadge}
                </span>
                <span className="mono" style={{ fontSize: '0.78rem', color: '#386b68' }}>
                  GET /health: <strong style={{ color: '#0d847d' }}>{health?.status?.toUpperCase() || 'OK'}</strong>
                </span>
              </div>
              <h2 style={{ fontSize: '1.22rem', fontWeight: 800, color: '#072a28', marginTop: 6 }}>
                {mt.title}
              </h2>
              <p style={{ fontSize: '0.82rem', color: '#386b68', marginTop: 2 }}>
                {mt.sub}
              </p>
            </div>
          </div>

          <SpringButton
            className="predict-btn"
            style={{ width: 'auto', marginTop: 0, padding: '10px 18px', fontSize: '0.85rem' }}
            onClick={onRefresh}
            disabled={isRefreshing}
          >
            <RefreshCw size={15} />
            <span>{isRefreshing ? mt.probingBtn : mt.probeBtn}</span>
          </SpringButton>
        </div>
      </div>

      {/* 4 Telemetry KPIs */}
      <div className="kpi-grid" style={{ marginBottom: 0 }}>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.maxPsi}</span>
            <Activity size={15} color="#0d847d" />
          </div>
          <div
            className="kpi-value"
            style={{
              color: hasCriticalDrift ? '#be123c' : hasModerateDrift ? '#b45309' : '#0d847d',
            }}
          >
            <AnimatedNumber
              value={Math.max(...simulatedDrift.map((d) => d.psi))}
              decimals={4}
            />
          </div>
          <div className="kpi-foot">
            <span>{mt.psiThresholds}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.recMape}</span>
            <CheckCircle2 size={15} color="#0d847d" />
          </div>
          <div className="kpi-value" style={{ color: '#084c48' }}>
            <AnimatedNumber value={performance.recent_mape} decimals={2} suffix="%" />
          </div>
          <div className="kpi-foot">
            <span className="badge-up">{performance.status.toUpperCase()}</span>
            <span>Ref: {performance.reference_mape}%</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.apiLatency}</span>
            <Server size={15} color="#0d847d" />
          </div>
          <div className="kpi-value" style={{ color: '#072a28' }}>
            <AnimatedNumber value={service.latency_p50_ms || 1.2} decimals={1} suffix=" ms" />
          </div>
          <div className="kpi-foot">
            <span>p95: {service.latency_p95_ms || 3.4} ms · Errors: {service.server_errors || 0}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.predsServed}</span>
            <Clock size={15} color="#b45309" />
          </div>
          <div className="kpi-value" style={{ color: '#b45309' }}>
            <AnimatedNumber value={service.predictions || 0} />
          </div>
          <div className="kpi-foot">
            <span>{mt.uptime}: {Math.round(service.uptime_seconds || 0)}s · {mt.lastData}: {data_freshness.last_period}</span>
          </div>
        </div>
      </div>

      {/* PSI Drift Analysis + Interactive What-If Drift Simulator */}
      <div className="card">
        <div className="card-header" style={{ flexWrap: 'wrap' }}>
          <div>
            <div className="card-title">
              <Sliders size={18} color="#0d847d" />
              <span>{mt.psiTableTitle}</span>
            </div>
            <div className="card-subtitle">
              {mt.psiFormula}
            </div>
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 12,
              background: 'var(--bg-grouped)',
              padding: '8px 14px',
              borderRadius: 12,
              border: '1px solid var(--border)',
            }}
          >
            <Radio size={15} color={simShiftPct > 0 ? '#b45309' : '#0d847d'} />
            <span style={{ fontSize: '0.79rem', fontWeight: 700, color: '#072a28' }}>
              {mt.simLabel}{' '}
              <strong className="mono" style={{ color: '#0d847d' }}>
                +{simShiftPct}% {mt.shockWord}
              </strong>
            </span>
            <input
              type="range"
              min={0}
              max={45}
              step={5}
              value={simShiftPct}
              onChange={(e) => setSimShiftPct(Number(e.target.value))}
              style={{ accentColor: '#0d847d', cursor: 'pointer', width: 110 }}
            />
            {simShiftPct > 0 && (
              <SpringButton
                className="chip"
                onClick={() => setSimShiftPct(0)}
                style={{ padding: '3px 10px', fontSize: '0.72rem', minHeight: 28 }}
              >
                {mt.resetBtn}
              </SpringButton>
            )}
          </div>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>{mt.colFeature}</th>
                <th>{mt.colRefMean}</th>
                <th>{mt.colCurMean}</th>
                <th>{mt.colShift}</th>
                <th>{mt.colPsi}</th>
                <th style={{ width: '28%' }}>{mt.colGauge}</th>
                <th>{mt.colStatus}</th>
              </tr>
            </thead>
            <tbody>
              {simulatedDrift.map((d) => {
                const pct = Math.min(100, (d.psi / 0.35) * 100)
                const barColor =
                  d.status === 'stable'
                    ? 'linear-gradient(90deg, #0d847d, #2bb5ad)'
                    : d.status === 'moderate'
                    ? 'linear-gradient(90deg, #d97706, #f59e0b)'
                    : 'linear-gradient(90deg, #be123c, #f43f5e)'
                return (
                  <tr key={d.feature}>
                    <td className="mono" style={{ fontWeight: 700, color: '#0d847d' }}>{d.feature}</td>
                    <td className="mono">{d.ref_mean.toLocaleString()} veh</td>
                    <td className="mono">{d.cur_mean.toLocaleString()} veh</td>
                    <td>
                      <span className={d.shift_pct >= 0 ? 'badge-up' : 'badge-down'}>
                        {d.shift_pct >= 0 ? `+${d.shift_pct}%` : `${d.shift_pct}%`}
                      </span>
                    </td>
                    <td className="mono" style={{ fontWeight: 700 }}>{d.psi.toFixed(4)}</td>
                    <td>
                      <div className="psi-track">
                        <motion.div
                          className="psi-fill"
                          style={{ background: barColor }}
                          initial={{ width: 0 }}
                          animate={{ width: `${Math.max(4, pct)}%` }}
                          transition={SPRING_PHYSICS}
                        />
                      </div>
                    </td>
                    <td>
                      <span
                        className={`status-pill ${d.status !== 'stable' ? 'warn' : ''}`}
                        style={{
                          padding: '3px 10px',
                          fontSize: '0.7rem',
                          ...(d.status === 'drift'
                            ? {
                                background: '#ffe4e6',
                                color: '#be123c',
                                borderColor: '#fda4af',
                              }
                            : {}),
                        }}
                      >
                        {d.status.toUpperCase()}
                      </span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Rolling 12-Month Performance + Recent Prediction Log */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <Activity size={18} color="#0d847d" />
                <span>{mt.rollingTitle}</span>
              </div>
              <div className="card-subtitle">{mt.rollingSub}</div>
            </div>
          </div>
          <div style={{ height: 265 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={performance.monthly} margin={{ top: 10, right: 16, left: 6, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.14)" />
                <XAxis dataKey="period" tick={{ fill: '#386b68', fontSize: 11 }} />
                <YAxis
                  yAxisId="left"
                  tick={{ fill: '#386b68', fontSize: 11 }}
                  tickFormatter={(v) => `${(v / 1000000).toFixed(1)}M`}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  domain={[0, 16]}
                  tick={{ fill: '#b45309', fontSize: 11 }}
                  tickFormatter={(v) => `${v}%`}
                />
                <Tooltip
                  contentStyle={{ background: '#faffff', border: '1px solid #5cd6ce', borderRadius: 10, color: '#072a28' }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar
                  yAxisId="left"
                  dataKey="actual_total"
                  name={mt.actNatFlow}
                  fill="#99e6df"
                  radius={[4, 4, 0, 0]}
                />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="predicted_total"
                  name={mt.predNatFlow}
                  stroke="#0d847d"
                  strokeWidth={2.5}
                  dot={{ r: 3, fill: '#0d847d' }}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="mape"
                  name={mt.monthlyMape}
                  stroke="#d97706"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <Server size={18} color="#0d847d" />
                <span>{mt.auditTitle}</span>
              </div>
              <div className="card-subtitle">{mt.auditSub}</div>
            </div>
          </div>
          <div style={{ maxHeight: 265, overflowY: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>{mt.colTime}</th>
                  <th>{mt.colToll}</th>
                  <th>{t.colPeriod}</th>
                  <th>{t.colPredictedFlow}</th>
                  <th>{mt.colMode}</th>
                  <th>{mt.colLatency}</th>
                </tr>
              </thead>
              <tbody>
                {(service.recent_predictions || []).length === 0 ? (
                  <tr>
                    <td colSpan={6} style={{ textAlign: 'center', color: '#386b68', padding: 24 }}>
                      {mt.emptyAudit}
                    </td>
                  </tr>
                ) : (
                  service.recent_predictions.map((item, idx) => (
                    <tr key={idx}>
                      <td className="mono" style={{ fontSize: '0.75rem', color: '#386b68' }}>
                        {new Date(item.at).toLocaleTimeString()}
                      </td>
                      <td style={{ fontWeight: 700 }}>{item.toll}</td>
                      <td className="mono">{item.period}</td>
                      <td className="mono" style={{ color: '#0d847d', fontWeight: 800 }}>
                        {item.predicted_flow.toLocaleString()}
                      </td>
                      <td>
                        <span className="chip" style={{ fontSize: '0.68rem', padding: '2px 8px', minHeight: 24 }}>
                          {item.type}
                        </span>
                      </td>
                      <td className="mono" style={{ color: '#065f46', fontWeight: 700 }}>{item.latency_ms} ms</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </motion.div>
  )
}
