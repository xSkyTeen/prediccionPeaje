import React, { useEffect, useState, useMemo } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Car, Truck, Cpu, ArrowRight, Gauge, Zap } from 'lucide-react'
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

export function HighwayTollVisualizer({ prediction, isPredicting, t }) {
  const flow = prediction?.predicted_flow || 85000
  const imd = Math.round(flow / 30)
  const hourly = Math.round(imd / 24)
  const isHighSeason = Number(prediction?.model_input?.TEMPORADA_ALTA) === 1

  const vehicles = useMemo(() => {
    const count = Math.min(14, Math.max(6, Math.round(flow / 18000) + 5))
    return Array.from({ length: count }, (_, i) => {
      const isHeavy = i % 3 === 0
      const lane = i % 2
      const baseSpeed = Math.max(2.1, 5.4 - Math.min(3.0, flow / 95000))
      const duration = baseSpeed + (i % 4) * 0.45
      const delay = (i * (duration / count)) % duration
      return { id: `${prediction?.period || 'init'}-${i}`, isHeavy, lane, duration, delay }
    })
  }, [flow, prediction?.period])

  return (
    <div className="highway-stage">
      <div className="highway-Header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <Gauge size={18} color="#0d847d" />
          <div>
            <div style={{ fontSize: '0.88rem', fontWeight: 700, color: '#072a28', display: 'flex', alignItems: 'center', gap: 8 }}>
              {t.highwayTitle} — {prediction?.toll_name || 'Camaná'}
              {isHighSeason && (
                <span
                  style={{
                    fontSize: '0.68rem',
                    padding: '2px 8px',
                    borderRadius: 999,
                    background: '#fef3c7',
                    border: '1px solid #f59e0b',
                    color: '#92400e',
                    fontWeight: 700,
                  }}
                >
                  {t.highwayHighSeason}
                </span>
              )}
            </div>
            <div style={{ fontSize: '0.76rem', color: '#386b68', fontWeight: 500 }}>
              {t.highwaySub.replace('{flow}', flow.toLocaleString())}
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 16, fontFamily: 'var(--font-mono)', fontSize: '0.77rem' }}>
          <div>
            <span style={{ color: '#386b68', fontWeight: 600 }}>{t.estDailyImd} </span>
            <strong style={{ color: '#0d847d' }}>
              <AnimatedNumber value={imd} /> {t.vehDay}
            </strong>
          </div>
          <div>
            <span style={{ color: '#386b68', fontWeight: 600 }}>{t.hourlyRate} </span>
            <strong style={{ color: '#084c48' }}>
              ~<AnimatedNumber value={hourly} /> {t.vehHr}
            </strong>
          </div>
        </div>
      </div>

      <div className="road-lanes">
        <div className="lane-divider" />

        {/* Central Toll Booth Electronic Gantry */}
        <motion.div
          className="toll-gate-arch"
          animate={
            isPredicting
              ? { scale: [1, 1.04, 1], boxShadow: ['0 0 16px #5cd6ce', '0 0 34px #2bb5ad', '0 0 16px #5cd6ce'] }
              : { scale: 1, boxShadow: '0 0 20px rgba(92, 214, 206, 0.65)' }
          }
          transition={SPRING_PHYSICS}
        >
          <div className="gate-sensor" />
          <div style={{ fontSize: '0.55rem', fontFamily: 'var(--font-mono)', color: '#072a28', fontWeight: 800 }}>
            {t.tollBoothLabel}
          </div>
          <div className="gate-sensor" style={{ background: '#14a39b', boxShadow: '0 0 10px #5cd6ce' }} />
        </motion.div>

        {/* Animated Vehicles */}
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

export function FeaturePipelineAnimator({ prediction, t }) {
  if (!prediction?.model_input) return null
  const inp = prediction.model_input

  const featureCards = [
    { key: 'LAG_1', label: 'LAG_1 (t - 1m)', val: Math.round(inp.LAG_1).toLocaleString(), desc: t.featDescriptions.LAG_1 },
    { key: 'LAG_2', label: 'LAG_2 (t - 2m)', val: Math.round(inp.LAG_2).toLocaleString(), desc: t.featDescriptions.LAG_2 },
    { key: 'LAG_3', label: 'LAG_3 (t - 3m)', val: Math.round(inp.LAG_3).toLocaleString(), desc: t.featDescriptions.LAG_3 },
    { key: 'LAG_12', label: 'LAG_12 (t - 12m)', val: Math.round(inp.LAG_12).toLocaleString(), desc: t.featDescriptions.LAG_12 },
    { key: 'MEDIA_3M', label: 'MEDIA_3M', val: Math.round(inp.MEDIA_3M).toLocaleString(), desc: t.featDescriptions.MEDIA_3M },
    { key: 'MES', label: 'MES / TRIMESTRE', val: `M${inp.MES} · Q${inp.TRIMESTRE}`, desc: t.featDescriptions.MES },
    { key: 'TEMPORADA_ALTA', label: 'TEMPORADA_ALTA', val: inp.TEMPORADA_ALTA ? t.peakFlag : t.regFlag, desc: t.featDescriptions.TEMPORADA_ALTA },
    { key: 'CODIGO_PEAJE', label: 'CODIGO_PEAJE', val: inp.CODIGO_PEAJE, desc: `${inp.DEPARTAMENTO} · ${inp.ADMINIST}` },
  ]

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
              .replace('{toll}', prediction.toll_name)
              .replace('{period}', prediction.period)}
          </div>
        </div>
        <span className="brand-badge" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <Zap size={12} /> {prediction.type === 'forecast' ? `h = +${prediction.horizon_months}m` : 'Backtest'}
        </span>
      </div>

      {/* Pipeline Steps Header */}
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
          <span className="chip active">{t.step1User}</span>
          <ArrowRight size={14} color="#386b68" />
          <span className="chip">{t.step2Lags}</span>
          <ArrowRight size={14} color="#386b68" />
          <span className="chip">{t.step3Prep}</span>
          <ArrowRight size={14} color="#386b68" />
          <span className="chip active">
            {t.step4Model.replace('{flow}', prediction.predicted_flow.toLocaleString())}
          </span>
        </div>
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={`${prediction.toll_code}-${prediction.period}`}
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
              initial={{ opacity: 0, scale: 0.94 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ ...SPRING_PHYSICS, delay: idx * 0.025 }}
            >
              <div className="feature-chip-name">{fc.label}</div>
              <div className="feature-chip-val">{fc.val}</div>
              <div className="feature-chip-desc">{fc.desc}</div>
            </motion.div>
          ))}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}
