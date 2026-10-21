import React from 'react'
import { motion, useReducedMotion } from 'framer-motion'

export const SPRING_PHYSICS = {
  type: 'spring',
  stiffness: 540,
  damping: 28,
  mass: 0.6,
}

export const TIGHT_SPRING = {
  type: 'spring',
  stiffness: 700,
  damping: 45,
  mass: 0.5,
}

/**
 * Apple HIG-grounded Button with physical spring physics & immediate press feedback
 * (`buttons.md › Best practices`: "Always include a press state for a custom button",
 *  `motion.md › Providing feedback`: "Aim for brevity and precision in feedback animations",
 *  `accessibility.md › Cognitive`: "Tightening animation springs to reduce bounce effects").
 */
export function SpringButton({
  children,
  onClick,
  className = '',
  disabled = false,
  title,
  style,
  scaleTap = 0.955,
  scaleHover = 1.02,
  type = 'button',
  ariaPressed,
}) {
  const prefersReduced = useReducedMotion()
  const transition = prefersReduced ? TIGHT_SPRING : SPRING_PHYSICS

  return (
    <motion.button
      type={type}
      className={className}
      onClick={onClick}
      disabled={disabled}
      title={title}
      style={style}
      aria-pressed={ariaPressed}
      whileHover={
        disabled || prefersReduced
          ? undefined
          : { scale: scaleHover, y: -1 }
      }
      whileTap={
        disabled
          ? undefined
          : { scale: prefersReduced ? 0.985 : scaleTap, y: prefersReduced ? 0 : 1 }
      }
      transition={transition}
    >
      {children}
    </motion.button>
  )
}

/**
 * Apple HIG Segmented Control (`segmented-controls.md › Best practices`:
 * "Use a segmented control to provide closely related choices that affect an object, state, or view.
 *  In general, keep segment size consistent.")
 */
export function SegmentedControl({
  id,
  options,
  value,
  onChange,
  ariaLabel,
  size = 'md',
}) {
  const prefersReduced = useReducedMotion()
  const spring = prefersReduced ? TIGHT_SPRING : { type: 'spring', stiffness: 520, damping: 32, mass: 0.65 }

  return (
    <div
      className={`hig-segmented ${size === 'sm' ? 'hig-segmented-sm' : ''}`}
      role="group"
      aria-label={ariaLabel}
    >
      {options.map((opt) => {
        const active = opt.value === value
        return (
          <motion.button
            key={opt.value}
            type="button"
            className={`hig-segment-btn ${active ? 'active' : ''}`}
            onClick={() => onChange(opt.value)}
            aria-pressed={active}
            whileTap={{ scale: prefersReduced ? 0.99 : 0.95 }}
            transition={spring}
          >
            {active && (
              <motion.span
                layoutId={`segThumb-${id}`}
                className="hig-segment-thumb"
                transition={spring}
              />
            )}
            <span className="hig-segment-label">
              {opt.icon && <opt.icon size={14} />}
              <span>{opt.label}</span>
            </span>
          </motion.button>
        )
      })}
    </div>
  )
}
