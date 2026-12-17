import React, { useEffect, useState, useMemo } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Car, Truck, Cpu, ArrowRight, Gauge, AlertTriangle, CheckCircle2 } from 'lucide-react'
import { SPRING_PHYSICS } from './SpringControl'

export function AnimatedNumber({ value, duration = 650, prefix = '', suffix = '', decimals = 0 }) {
  const [display, setDisplay] = useState(value ?? 0)

  useEffect(() => {
    if (value == null || Number.isNaN(Number(value))) return
    const startVal = display
    const endVal = Number(value)
    const startTime = performance.now()
    let rafId

    const step = (now) => {
      const elapsed = now - startTime
      const t = Math.min(elapsed / duration, 1)
      const eased = 1 - Math.pow(1 - t, 4)
      const current = startVal + (endVal - startVal) * eased
      setDisplay(current)
      if (t < 1) {
        rafId = requestAnimationFrame(step)
      }
    }
    rafId = requestAnimationFrame(step)
    return () => cancelAnimationFrame(rafId)
  }, [value, duration])

  const formatted = Number(display).toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })

  return (
    <span>
      {prefix}
      {formatted}
      {suffix}
    </span>
  )
}

export function HighwayTollVisualizer({ analysis, isAnalyzing, lang, t }) {
  const flow = analysis?.evaluated_flow ?? 85000
  const heavyPct = analysis?.heavy_share_pct ?? 38
  const isAnomaly = Boolean(analysis?.is_anomaly)
  const clusterName = lang === 'es' ? analysis?.cluster?.cluster_name_es : analysis?.cluster?.cluster_name
  const clusterColor = analysis?.cluster?.color || '#0d847d'
  const imd = Math.round(flow / 30)

  const vehicles = useMemo(() => {
    const count = Math.min(14, Math.max(5, Math.round(flow / 18000) + 4))
    const heavyRatio = heavyPct / 100
    return Array.from({ length: count }, (_, i) => {
      const isHeavy = (i / count) < heavyRatio
      const lane = i % 2
      const baseSpeed = Math.max(2.1, 5.4 - Math.min(3.0, flow / 95000))
      const duration = baseSpeed + (i % 4) * 0.45
      const delay = (i * (duration / count)) % duration
      return { id: `${analysis?.period || 'init'}-${Math.round(heavyPct)}-${i}`, isHeavy, lane, duration, delay }
    })
  }, [flow, heavyPct, analysis?.period])

  return (
    <div
      className="highway-stage"
      style={
        isAnomaly
          ? {
              background: 'linear-gradient(180deg, #fff1f2 0%, #ffe4e6 100%)',
              borderColor: '#fb7185',
            }
          : undefined
      }
    >
      <div className="highway-Header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          {isAnomaly ? <AlertTriangle size={18} color="#be123c" /> : <Gauge size={18} color="#0d847d" />}
          <div>
            <div
              style={{
                fontSize: '0.88rem',
                fontWeight: 700,
                color: '#072a28',
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                flexWrap: 'wrap',
              }}
            >
              <span>
                {t.highwayTitle} — {analysis?.toll_name || 'Camaná'}
              </span>
              {clusterName && (
                <span
                  className="cluster-pill"
                  style={{
                    background: '#faffff',
                    color: clusterColor,
                    borderColor: clusterColor,
                  }}
                >
                  C{analysis?.cluster?.cluster_id} · {clusterName}
                </span>
              )}
              {isAnomaly && (
                <span className="badge-down" style={{ fontSize: '0.68rem' }}>
                  ● {t.highwayAnomalyBadge} ({analysis?.anomaly_score}/100)
                </span>
              )}
            </div>
            <div style={{ fontSize: '0.76rem', color: isAnomaly ? '#9f1239' : '#386b68', fontWeight: 500 }}>
              {t.highwaySub
                .replace('{flow}', flow.toLocaleString())
                .replace('{heavy}', heavyPct.toFixed(1))}
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 16, fontFamily: 'var(--font-mono)', fontSize: '0.77rem' }}>
          <div>
            <span style={{ color: '#386b68', fontWeight: 600 }}>{t.estDailyImd} </span>
            <strong style={{ color: isAnomaly ? '#be123c' : '#0d847d' }}>
              <AnimatedNumber value={imd} /> {t.vehDay}
            </strong>
          </div>
          <div>
            <span style={{ color: '#386b68', fontWeight: 600 }}>{t.heavyLabel} </span>
            <strong style={{ color: '#084c48' }}>{heavyPct.toFixed(1)}%</strong>
          </div>
        </div>
      </div>

      <div
        className="road-lanes"
        style={{
          borderTopColor: isAnomaly ? '#f43f5e' : '#2bb5ad',
          borderBottomColor: isAnomaly ? '#f43f5e' : '#2bb5ad',
        }}
      >
        <div className="lane-divider" />

        <motion.div
          className="toll-gate-arch"
          style={
            isAnomaly
              ? { borderColor: '#be123c', boxShadow: '0 0 24px rgba(244, 63, 94, 0.7)' }
              : undefined
          }
          animate={
            isAnalyzing
              ? { scale: [1, 1.05, 1] }
              : { scale: 1 }
          }
          transition={SPRING_PHYSICS}
        >
          <div
            className="gate-sensor"
            style={{ background: isAnomaly ? '#e11d48' : '#0d847d', boxShadow: isAnomaly ? '0 0 10px #fb7185' : undefined }}
          />
          <div style={{ fontSize: '0.55rem', fontFamily: 'var(--font-mono)', color: '#072a28', fontWeight: 800 }}>
            {t.tollBoothLabel}
          </div>
          <div
            className="gate-sensor"
            style={{ background: isAnomaly ? '#f43f5e' : '#14a39b', boxShadow: isAnomaly ? '0 0 10px #fb7185' : undefined }}
          />
        </motion.div>

        {vehicles.map((v) => (
          <motion.div
            key={v.id}
            className={`vehicle-dot ${v.isHeavy ? 'vehicle-heavy' : 'vehicle-light'}`}
            style={{ top: v.lane === 0 ? 11 : 48 }}
            initial={{ left: '-12%' }}
            animate={{ left: '108%' }}
            transition={{
              duration: v.duration,
              delay: v.delay,
              repeat: Infinity,
              ease: 'linear',
            }}
          >
            {v.isHeavy ? <Truck size={12} /> : <Car size={12} />}
            <span>{v.isHeavy ? 'HVY' : 'LGT'}</span>
          </motion.div>
        ))}
      </div>
    </div>
  )
}

export function FeaturePipelineAnimator({ analysis, t }) {
  if (!analysis?.profile_input || !analysis?.anomaly_input) return null
  const pi = analysis.profile_input
  const ai = analysis.anomaly_input

  const featureCards = [
    { key: 'LOG_FLOW', branch: 'PCA+KMeans', val: pi.LOG_FLOW.toFixed(2), desc: t.featDescriptions.LOG_FLOW },
    { key: 'HEAVY_RATIO', branch: 'PCA+KMeans', val: `${(pi.HEAVY_RATIO * 100).toFixed(1)}%`, desc: t.featDescriptions.HEAVY_RATIO },
    { key: 'EXTRA_HEAVY_RATIO', branch: 'PCA+KMeans', val: `${(pi.EXTRA_HEAVY_RATIO * 100).toFixed(1)}%`, desc: t.featDescriptions.EXTRA_HEAVY_RATIO },
    { key: 'SEASONALITY_IDX', branch: 'PCA+KMeans', val: `${pi.SEASONALITY_IDX.toFixed(2)}x`, desc: t.featDescriptions.SEASONALITY_IDX },
    { key: 'VOLATILITY_IQR', branch: 'PCA+KMeans', val: pi.VOLATILITY_IQR.toFixed(3), desc: t.featDescriptions.VOLATILITY_IQR },
    { key: 'MOM_PCT', branch: 'IsoForest', val: `${(ai.MOM_PCT * 100).toFixed(1)}%`, desc: t.featDescriptions.MOM_PCT },
    { key: 'YOY_PCT', branch: 'IsoForest', val: `${(ai.YOY_PCT * 100).toFixed(1)}%`, desc: t.featDescriptions.YOY_PCT },
    { key: 'DEV_FROM_TREND', branch: 'IsoForest', val: `${(ai.DEV_FROM_TREND * 100).toFixed(1)}%`, desc: t.featDescriptions.DEV_FROM_TREND },
    { key: 'HEAVY_SHIFT', branch: 'IsoForest', val: `${(ai.HEAVY_SHIFT * 100).toFixed(1)} pp`, desc: t.featDescriptions.HEAVY_SHIFT },
  ]

  const verdictTxt = analysis.is_anomaly ? t.kpiStatusAnomaly : t.kpiStatusNormal

  return (
    <div className="card" style={{ marginTop: 18 }}>
      <div className="card-header">
        <div>
          <div className="card-title">
            <Cpu size={18} color="#0d847d" />
            <span>{t.pipelineTitle}</span>
          </div>
          <div className="card-subtitle">
            {t.pipelineSub
              .replace('{toll}', analysis.toll_name)
              .replace('{period}', analysis.period)}
          </div>
        </div>
        <span className={analysis.is_anomaly ? 'badge-down' : 'badge-up'} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          {analysis.is_anomaly ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />}
          {analysis.anomaly_score} / 100
        </span>
      </div>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          padding: '10px 14px',
          borderRadius: 12,
          background: 'var(--bg-grouped)',
          border: '1px solid var(--border)',
          marginBottom: 12,
          flexWrap: 'wrap',
          fontSize: '0.78rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span className="chip active">{t.step1Station.replace('{period}', analysis.period)}</span>
          <ArrowRight size={14} color="#386b68" />
          <span className="chip">{t.step2Cluster.replace('{cid}', analysis.cluster?.cluster_id)}</span>
          <ArrowRight size={14} color="#386b68" />
          <span className="chip">{t.step3Anom}</span>
          <ArrowRight size={14} color="#386b68" />
          <span
            className="chip active"
            style={
              analysis.is_anomaly
                ? { background: '#ffe4e6', borderColor: '#fda4af', color: '#be123c' }
                : undefined
            }
          >
            {t.step4Verdict
              .replace('{status}', verdictTxt)
              .replace('{score}', analysis.anomaly_score)}
          </span>
        </div>
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={`${analysis.toll_code}-${analysis.period}-${analysis.evaluated_flow}`}
          className="pipeline-flow"
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -6 }}
          transition={SPRING_PHYSICS}
        >
          {featureCards.map((fc, idx) => (
            <motion.div
              key={fc.key}
              className="feature-chip-card"
              style={
                fc.key === analysis.primary_driver && analysis.is_anomaly
                  ? { borderColor: '#fb7185', background: '#fff1f2' }
                  : undefined
              }
              initial={{ opacity: 0, scale: 0.94 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ ...SPRING_PHYSICS, delay: idx * 0.02 }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div className="feature-chip-name">{fc.key}</div>
                <span style={{ fontSize: '0.62rem', fontWeight: 700, color: '#386b68' }}>{fc.branch}</span>
              </div>
              <div className="feature-chip-val">{fc.val}</div>
              <div className="feature-chip-desc">{fc.desc}</div>
            </motion.div>
          ))}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}
