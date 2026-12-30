package com.vox.assistant.ol.ui.screens

import android.content.Context
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.vox.assistant.ol.R
import com.vox.assistant.ol.ui.components.VoxWaveformView
import com.vox.assistant.ol.ui.theme.VoxColors
import com.vox.assistant.ol.ui.theme.VoxTypography
import com.vox.assistant.ol.ui.theme.VoxUi
import com.vox.assistant.ol.ui.theme.applyStyle

class SplashScreenView(context: Context) : FrameLayout(context) {

    private val waveformView = VoxWaveformView(context, strokeWidthDp = 6.5f)

    init {
        setBackgroundColor(VoxColors.Surface)
        val pad = VoxUi.dp(context, 24f)
        setPadding(pad, pad, pad, pad)

        val centerColumn = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
        }

        waveformView.configure(isActive = false, audioLevel = 0f, animateIdle = true)
        centerColumn.addView(
            waveformView,
            LinearLayout.LayoutParams(VoxUi.dp(context, 188f), VoxUi.dp(context, 92f))
        )

        val title = TextView(context).apply {
            text = context.getString(R.string.app_name)
            applyStyle(VoxTypography.DisplaySmall, VoxColors.TextPrimary)
        }
        centerColumn.addView(
            title,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = VoxUi.dp(context, 26f)
            }
        )

        val subtitle = TextView(context).apply {
            text = context.getString(R.string.splash_subtitle)
            applyStyle(VoxTypography.BodyLarge, VoxColors.TextSecondary)
        }
        centerColumn.addView(
            subtitle,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = VoxUi.dp(context, 8f)
            }
        )

        addView(
            centerColumn,
            LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT, Gravity.CENTER)
        )

        val readyRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, VoxUi.dp(context, 28f))
        }
        val dot = View(context).apply {
            background = VoxUi.circleBox(VoxColors.EmeraldGreen)
        }
        readyRow.addView(dot, LinearLayout.LayoutParams(VoxUi.dp(context, 10f), VoxUi.dp(context, 10f)))

        val readyLabel = TextView(context).apply {
            text = context.getString(R.string.splash_ready)
            applyStyle(VoxTypography.TitleSmall, VoxColors.TextPrimary)
        }
        readyRow.addView(
            readyLabel,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                marginStart = VoxUi.dp(context, 8f)
            }
        )

        addView(
            readyRow,
            LayoutParams(
                LayoutParams.WRAP_CONTENT,
                LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            )
        )
    }
}
