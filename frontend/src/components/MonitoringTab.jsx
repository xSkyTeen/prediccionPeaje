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
    return <div className="card">Loading unsupervised MLOps telemetry…</div>
  }

  const mt = t.monTab
  const { drift = [], drift_thresholds, performance, data_freshness, service = {} } = monitoring

  const simulatedDrift = drift.map((d) => {
    const addedPsi = simShiftPct === 0 ? 0 : Math.pow(simShiftPct / 100, 1.55) * 1.45
    const psi = Number((d.psi + addedPsi).toFixed(4))
    const status =
      psi < drift_thresholds.stable ? 'stable' : psi < drift_thresholds.moderate ? 'moderate' : 'drift'
    const curMean = Number((d.cur_mean * (1 + simShiftPct / 100)).toFixed(d.unit === 'veh' ? 0 : 2))
    const shiftPct =
      Math.abs(d.ref_mean) > 1e-6
        ? Number((((curMean - d.ref_mean) / Math.abs(d.ref_mean)) * 100).toFixed(1))
        : 0
    return { ...d, psi, status, cur_mean: curMean, shift_pct: shiftPct }
  })

  const hasCriticalDrift = simulatedDrift.some((d) => d.status === 'drift')
  const hasModerateDrift = simulatedDrift.some((d) => d.status === 'moderate')
  const recentAudit = service.recent_analyses || []

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={SPRING_PHYSICS}
      style={{ display: 'flex', flexDirection: 'column', gap: 18 }}
    >
      {/* Top Health & Drift Decision Banner */}
      <div className={`card ${hasCriticalDrift ? 'card-glow-amber' : 'card-glow-cyan'}`}>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 14,
          }}
        >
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
                  <span
                    className="pulse-dot"
                    style={{ background: hasCriticalDrift ? '#d97706' : '#0d9488' }}
                  />
                  {hasCriticalDrift ? mt.driftAlert : hasModerateDrift ? mt.modWatch : mt.healthyBadge}
                </span>
                <span className="mono" style={{ fontSize: '0.78rem', color: '#386b68' }}>
                  GET /health: <strong style={{ color: '#0d847d' }}>{health?.status?.toUpperCase() || 'OK'}</strong>
                </span>
              </div>
              <h2 style={{ fontSize: '1.22rem', fontWeight: 800, color: '#072a28', marginTop: 6 }}>
                {mt.title}
              </h2>
              <p style={{ fontSize: '0.82rem', color: '#386b68', marginTop: 2 }}>{mt.sub}</p>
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
            style={{ color: hasCriticalDrift ? '#be123c' : hasModerateDrift ? '#b45309' : '#0d847d' }}
          >
            <AnimatedNumber value={Math.max(...simulatedDrift.map((d) => d.psi))} decimals={4} />
          </div>
          <div className="kpi-foot">
            <span>{mt.psiThresholds}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.recAnomRate}</span>
            <CheckCircle2 size={15} color="#0d847d" />
          </div>
          <div className="kpi-value" style={{ color: '#084c48' }}>
            <AnimatedNumber value={performance.recent_anomaly_rate_pct} decimals={2} suffix="%" />
          </div>
          <div className="kpi-foot">
            <span className="badge-up">{performance.status.toUpperCase()}</span>
            <span>Ref: {performance.reference_anomaly_rate_pct}%</span>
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
            <span>
              p95: {service.latency_p95_ms || 3.4} ms · Errors: {service.server_errors || 0}
            </span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{mt.analysesServed}</span>
            <Clock size={15} color="#b45309" />
          </div>
          <div className="kpi-value" style={{ color: '#b45309' }}>
            <AnimatedNumber value={service.analyses || 0} />
          </div>
          <div className="kpi-foot">
            <span>
              {mt.uptime}: {Math.round(service.uptime_seconds || 0)}s · {mt.lastData}:{' '}
              {data_freshness.last_period}
            </span>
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
            <div className="card-subtitle">{mt.psiFormula}</div>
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
                    <td className="mono" style={{ fontWeight: 700, color: '#0d847d' }}>
                      {d.feature}
                    </td>
                    <td className="mono">
                      {d.ref_mean.toLocaleString()} {d.unit}
                    </td>
                    <td className="mono">
                      {d.cur_mean.toLocaleString()} {d.unit}
                    </td>
                    <td>
                      <span className={d.shift_pct >= 0 ? 'badge-up' : 'badge-down'}>
                        {d.shift_pct >= 0 ? `+${d.shift_pct}%` : `${d.shift_pct}%`}
                      </span>
                    </td>
                    <td className="mono" style={{ fontWeight: 700 }}>
                      {d.psi.toFixed(4)}
                    </td>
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

      {/* Rolling 12-Month Anomaly Rate + Recent Evaluation Audit Log */}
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
          <div style={{ height: 240 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={performance.monthly || []} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.14)" />
                <XAxis dataKey="period" tick={{ fill: '#386b68', fontSize: 10 }} />
                <YAxis yAxisId="left" tick={{ fill: '#386b68', fontSize: 10 }} unit="%" />
                <YAxis yAxisId="right" orientation="right" tick={{ fill: '#0d847d', fontSize: 10 }} domain={[0, 100]} />
                <Tooltip
                  contentStyle={{
                    background: '#faffff',
                    border: '1px solid #5cd6ce',
                    borderRadius: 10,
                    color: '#072a28',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar
                  yAxisId="left"
                  dataKey="anomaly_rate_pct"
                  name={mt.anomRateName}
                  fill="#0d847d"
                  radius={[5, 5, 0, 0]}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="mean_anomaly_score"
                  name={mt.meanScoreName}
                  stroke="#d97706"
                  strokeWidth={2.4}
                  dot={{ r: 3 }}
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

          {recentAudit.length > 0 ? (
            <div style={{ maxHeight: 240, overflowY: 'auto' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>{mt.colTime}</th>
                    <th>{mt.colToll}</th>
                    <th>{mt.colCluster}</th>
                    <th>{mt.colVerdict}</th>
                    <th>{mt.colLatency}</th>
                  </tr>
                </thead>
                <tbody>
                  {recentAudit.map((row, idx) => (
                    <tr key={idx}>
                      <td className="mono" style={{ fontSize: '0.73rem' }}>
                        {row.at?.slice(11, 19)}
                      </td>
                      <td style={{ fontWeight: 700 }}>
                        {row.toll}{' '}
                        <span className="mono" style={{ fontSize: '0.72rem', color: '#386b68' }}>
                          ({row.period})
                        </span>
                      </td>
                      <td style={{ fontSize: '0.75rem' }}>{row.cluster_name}</td>
                      <td>
                        <span className={row.is_anomaly ? 'badge-down' : 'badge-up'}>
                          {row.anomaly_score} / 100
                        </span>
                      </td>
                      <td className="mono">{row.latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ fontSize: '0.82rem', color: '#386b68', padding: '12px 4px' }}>
              {mt.emptyAudit}
            </div>
          )}
        </div>
      </div>
    </motion.div>
  )
}
