package com.vox.assistant.ol.ui.components

import android.animation.ValueAnimator
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import android.view.Gravity
import android.view.View
import android.view.animation.LinearInterpolator
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import com.vox.assistant.ol.R
import com.vox.assistant.ol.ui.theme.VoxColors
import com.vox.assistant.ol.ui.theme.VoxTypography
import com.vox.assistant.ol.ui.theme.VoxUi
import com.vox.assistant.ol.ui.theme.applyStyle
import kotlin.math.PI
import kotlin.math.sin

enum class BadgeTone { GREEN, BLUE, AMBER, RED }

private val BASE_WAVE_WEIGHTS = floatArrayOf(
    0.16f, 0.28f, 0.48f, 0.32f, 0.68f, 0.42f, 1.0f,
    0.42f, 0.68f, 0.32f, 0.48f, 0.28f, 0.16f
)

class VoxWaveformView(
    context: Context,
    strokeWidthDp: Float = 5.5f,
    barColor: Int = VoxColors.RoyalBlue
) : View(context) {

    private var isActiveState: Boolean = false
    private var animateIdleState: Boolean = false
    private var targetLevel: Float = 0f
    private var smoothedLevel: Float = 0f
    private var phase: Float = 0f
    private var drawGlow: Boolean = false
    private var currentBarColor: Int = barColor

    private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeWidth = VoxUi.dpF(context, strokeWidthDp)
        color = barColor
    }

    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private var animator: ValueAnimator? = null

    init {
        contentDescription = context.getString(R.string.cd_waveform)
    }

    fun configure(
        isActive: Boolean,
        audioLevel: Float,
        animateIdle: Boolean,
        barColor: Int = currentBarColor,
        drawGlow: Boolean = false
    ) {
        val animationChanged = (isActiveState != isActive) || (animateIdleState != animateIdle)
        isActiveState = isActive
        animateIdleState = animateIdle
        targetLevel = audioLevel.coerceIn(0f, 1f)
        currentBarColor = barColor
        this.drawGlow = drawGlow

        if (isAttachedToWindow) {
            if (isActiveState || animateIdleState) {
                if (animationChanged || animator?.isRunning != true) {
                    startWaveAnimation()
                }
            } else {
                stopWaveAnimation()
            }
        }
        invalidate()
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        if (isActiveState || animateIdleState) {
            startWaveAnimation()
        }
    }

    override fun onDetachedFromWindow() {
        stopWaveAnimation()
        super.onDetachedFromWindow()
    }

    private fun startWaveAnimation() {
        animator?.cancel()
        val duration = if (isActiveState) 1300L else 2400L
        animator = ValueAnimator.ofFloat(0f, (PI * 2.0).toFloat()).apply {
            this.duration = duration
            repeatCount = ValueAnimator.INFINITE
            interpolator = LinearInterpolator()
            addUpdateListener { anim ->
                phase = anim.animatedValue as Float
                smoothedLevel += (targetLevel - smoothedLevel) * 0.25f
                invalidate()
            }
            start()
        }
    }

    private fun stopWaveAnimation() {
        animator?.cancel()
        animator = null
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        if (drawGlow && isActiveState) {
            val radius = (w * 0.45f).coerceAtLeast(1f)
            val cy = h * 0.42f
            glowPaint.shader = RadialGradient(
                w / 2f,
                cy,
                radius,
                intArrayOf(VoxColors.withAlpha(VoxColors.RoyalBlue, 0.11f), VoxColors.Transparent),
                floatArrayOf(0f, 1f),
                Shader.TileMode.CLAMP
            )
            canvas.drawCircle(w / 2f, cy, radius, glowPaint)
        }

        val step = w / (BASE_WAVE_WEIGHTS.size + 1)
        val centerY = h / 2f
        val maxHalfH = (h / 2f) * 0.94f
        barPaint.color = if (isActiveState || animateIdleState) {
            currentBarColor
        } else {
            VoxColors.withAlpha(currentBarColor, 0.42f)
        }

        for (index in BASE_WAVE_WEIGHTS.indices) {
            val base = BASE_WAVE_WEIGHTS[index]
            val ratio = when {
                isActiveState -> {
                    val ripple = 0.5f + 0.5f * sin((phase + index * 0.65f).toDouble()).toFloat()
                    val energy = (0.38f + smoothedLevel * 0.85f).coerceIn(0.35f, 1.15f)
                    (base * energy * (0.72f + 0.42f * ripple)).coerceIn(0.14f, 1f)
                }
                animateIdleState -> {
                    val breath = 0.86f + 0.14f * sin((phase + index * 0.5f).toDouble()).toFloat()
                    (base * breath).coerceIn(0.12f, 1f)
                }
                else -> base * 0.78f
            }
            val x = step * (index + 1)
            val halfH = maxHalfH * ratio
            canvas.drawLine(x, centerY - halfH, x, centerY + halfH, barPaint)
        }
    }
}

fun createWhiteCard(
    context: Context,
    onClick: (() -> Unit)? = null
): LinearLayout {
    return LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        elevation = VoxUi.dpF(context, 3f)
        background = if (onClick != null) {
            VoxUi.roundedRippleBox(
                context = context,
                fillColor = VoxColors.Surface,
                cornerRadiusDp = 16f,
                strokeWidthDp = 1f,
                strokeColor = VoxColors.CardBorder
            )
        } else {
            VoxUi.roundedBox(
                context = context,
                fillColor = VoxColors.Surface,
                cornerRadiusDp = 16f,
                strokeWidthDp = 1f,
                strokeColor = VoxColors.CardBorder
            )
        }
        if (onClick != null) {
            isClickable = true
            isFocusable = true
            setOnClickListener { onClick() }
        }
    }
}

class StatusBadgeView(context: Context) : TextView(context) {
    init {
        applyStyle(VoxTypography.LabelMedium, VoxColors.EmeraldGreen, overrideSizeSp = 11.5f)
        setPadding(VoxUi.dp(context, 11f), VoxUi.dp(context, 5f), VoxUi.dp(context, 11f), VoxUi.dp(context, 5f))
        setStatus(text = "", tone = BadgeTone.GREEN)
    }

    fun setStatus(text: String, tone: BadgeTone) {
        val (bg, fg) = when (tone) {
            BadgeTone.GREEN -> VoxColors.SoftGreenBg to VoxColors.EmeraldGreen
            BadgeTone.BLUE -> VoxColors.SoftBlueBg to VoxColors.RoyalBlue
            BadgeTone.AMBER -> VoxColors.SoftAmberBg to VoxColors.Amber
            BadgeTone.RED -> VoxColors.SoftRedBg to VoxColors.CoralRed
        }
        this.text = text
        setTextColor(fg)
        background = VoxUi.roundedBox(context, fillColor = bg, cornerRadiusDp = 20f)
    }
}

fun createVoxSwitch(
    context: Context,
    onCheckedChange: (Boolean) -> Unit
): Switch {
    return Switch(context).apply {
        minimumWidth = VoxUi.dp(context, 48f)
        minimumHeight = VoxUi.dp(context, 48f)
        thumbTintList = ColorStateList.valueOf(VoxColors.White)
        trackTintList = ColorStateList(
            arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()),
            intArrayOf(VoxColors.RoyalBlue, VoxColors.SliderTrack)
        )
        setOnCheckedChangeListener { _, isChecked ->
            if (tag != "suppress_callback") {
                onCheckedChange(isChecked)
            }
        }
    }
}

fun Switch.setCheckedSilently(checked: Boolean) {
    if (isChecked == checked) return
    tag = "suppress_callback"
    isChecked = checked
    tag = null
}

class VoxSliderView(
    context: Context,
    private val minValue: Float = 0.2f,
    private val maxValue: Float = 1.0f,
    private val onValueChange: (Float) -> Unit
) : FrameLayout(context) {

    private var suppressChange = false
    private val seekBar = SeekBar(context).apply {
        max = STEPS
        minimumHeight = VoxUi.dp(context, 48f)
        progressTintList = ColorStateList.valueOf(VoxColors.RoyalBlue)
        progressBackgroundTintList = ColorStateList.valueOf(VoxColors.SliderTrack)
        thumbTintList = ColorStateList.valueOf(VoxColors.RoyalBlue)
        setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (fromUser && !suppressChange) {
                    val ratio = progress.toFloat() / STEPS.toFloat()
                    onValueChange((minValue + ratio * (maxValue - minValue)).coerceIn(minValue, maxValue))
                }
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
    }

    init {
        addView(seekBar, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT))
    }

    fun setValue(value: Float) {
        val clamped = value.coerceIn(minValue, maxValue)
        val span = (maxValue - minValue).coerceAtLeast(0.0001f)
        val progress = (((clamped - minValue) / span) * STEPS).toInt().coerceIn(0, STEPS)
        if (seekBar.progress != progress) {
            suppressChange = true
            seekBar.progress = progress
            suppressChange = false
        }
    }

    fun setSliderTag(tagName: String) {
        seekBar.contentDescription = tagName
    }

    private companion object {
        const val STEPS = 100
    }
}

class FloatingPillOverlayView(
    context: Context,
    onDismiss: () -> Unit
) : LinearLayout(context) {

    private val pillCard = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        elevation = VoxUi.dpF(context, 14f)
        val padH = VoxUi.dp(context, 16f)
        val padV = VoxUi.dp(context, 14f)
        setPadding(padH, padV, padH, padV)
        isClickable = true
        isFocusable = true
        setOnClickListener { onDismiss() }
    }

    private val waveform = VoxWaveformView(context, strokeWidthDp = 3.5f)
    private val statusIconBadge = FrameLayout(context)
    private val statusIconView = ImageView(context)
    private val titleView = TextView(context).apply {
        applyStyle(VoxTypography.TitleMedium, VoxColors.TextPrimary, overrideSizeSp = 15f)
    }
    private val subtitleView = TextView(context).apply {
        applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary)
    }
    private val distanceBadge = TextView(context).apply {
        applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary, overrideSizeSp = 11.5f)
        setPadding(VoxUi.dp(context, 10f), VoxUi.dp(context, 3f), VoxUi.dp(context, 10f), VoxUi.dp(context, 3f))
        elevation = VoxUi.dpF(context, 4f)
        background = VoxUi.roundedBox(
            context = context,
            fillColor = VoxColors.withAlpha(VoxColors.Surface, 0.94f),
            cornerRadiusDp = 14f,
            strokeWidthDp = 1f,
            strokeColor = VoxColors.CardBorder
        )
    }

    init {
        orientation = VERTICAL
        gravity = Gravity.CENTER_HORIZONTAL
        val sidePad = VoxUi.dp(context, 18f)
        setPadding(sidePad, 0, sidePad, 0)

        val micCircle = FrameLayout(context).apply {
            background = VoxUi.circleBox(VoxColors.SurfaceSubtle)
            val icon = ImageView(context).apply {
                setImageResource(R.drawable.ic_vox_mic)
                imageTintList = ColorStateList.valueOf(VoxColors.RoyalBlue)
                contentDescription = null
            }
            val iconSize = VoxUi.dp(context, 19f)
            addView(icon, FrameLayout.LayoutParams(iconSize, iconSize, Gravity.CENTER))
        }

        val textCol = LinearLayout(context).apply {
            orientation = VERTICAL
        }

        val subRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val badgeSize = VoxUi.dp(context, 16f)
        val statusImgSize = VoxUi.dp(context, 11f)
        statusIconBadge.addView(statusIconView, FrameLayout.LayoutParams(statusImgSize, statusImgSize, Gravity.CENTER))
        subRow.addView(statusIconBadge, LayoutParams(badgeSize, badgeSize).apply {
            marginEnd = VoxUi.dp(context, 6f)
        })
        subRow.addView(subtitleView, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))

        textCol.addView(titleView)
        textCol.addView(subRow, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
            topMargin = VoxUi.dp(context, 3f)
        })

        val closeIcon = ImageView(context).apply {
            setImageResource(R.drawable.ic_vox_close)
            imageTintList = ColorStateList.valueOf(VoxColors.withAlpha(VoxColors.TextSecondary, 0.7f))
            contentDescription = "Dismiss notification"
        }

        pillCard.addView(waveform, LayoutParams(VoxUi.dp(context, 48f), VoxUi.dp(context, 32f)))
        pillCard.addView(micCircle, LayoutParams(VoxUi.dp(context, 34f), VoxUi.dp(context, 34f)).apply {
            marginStart = VoxUi.dp(context, 10f)
        })
        pillCard.addView(textCol, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
            marginStart = VoxUi.dp(context, 12f)
        })
        pillCard.addView(closeIcon, LayoutParams(VoxUi.dp(context, 18f), VoxUi.dp(context, 18f)).apply {
            marginStart = VoxUi.dp(context, 6f)
        })

        addView(pillCard, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT))
        addView(distanceBadge, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
            topMargin = VoxUi.dp(context, 8f)
        })
    }

    fun bind(title: String, subtitle: String, distanceNote: String, succeeded: Boolean) {
        pillCard.background = VoxUi.roundedRippleBox(
            context = context,
            fillColor = VoxColors.withAlpha(VoxColors.Surface, 0.97f),
            cornerRadiusDp = 24f,
            strokeWidthDp = 1f,
            strokeColor = if (succeeded) VoxColors.SoftBlueBorder else VoxColors.SoftRedBg
        )
        waveform.configure(
            isActive = succeeded,
            audioLevel = if (succeeded) 0.5f else 0.1f,
            animateIdle = false,
            barColor = if (succeeded) VoxColors.RoyalBlue else VoxColors.Amber
        )
        statusIconBadge.background = VoxUi.circleBox(
            if (succeeded) VoxColors.EmeraldGreen else VoxColors.Amber
        )
        statusIconView.setImageResource(if (succeeded) R.drawable.ic_vox_check else R.drawable.ic_vox_warning)
        statusIconView.imageTintList = ColorStateList.valueOf(VoxColors.White)
        statusIconView.contentDescription = context.getString(R.string.cd_command_executed)
        titleView.text = title
        subtitleView.text = subtitle
        distanceBadge.text = distanceNote
    }
}
