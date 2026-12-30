package com.vox.assistant.ol.ui.theme

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.util.TypedValue
import android.view.View

object VoxUi {
    fun dp(context: Context, value: Float): Int {
        return TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            value,
            context.resources.displayMetrics
        ).toInt()
    }

    fun dpF(context: Context, value: Float): Float {
        return TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            value,
            context.resources.displayMetrics
        )
    }

    fun roundedBox(
        context: Context,
        fillColor: Int,
        cornerRadiusDp: Float,
        strokeWidthDp: Float = 0f,
        strokeColor: Int = VoxColors.Transparent
    ): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            setColor(fillColor)
            cornerRadius = dpF(context, cornerRadiusDp)
            if (strokeWidthDp > 0f) {
                setStroke(dp(context, strokeWidthDp).coerceAtLeast(1), strokeColor)
            }
        }
    }

    fun roundedRippleBox(
        context: Context,
        fillColor: Int,
        cornerRadiusDp: Float,
        strokeWidthDp: Float = 0f,
        strokeColor: Int = VoxColors.Transparent,
        rippleColor: Int = VoxColors.withAlpha(VoxColors.RoyalBlue, 0.14f)
    ): RippleDrawable {
        val base = roundedBox(context, fillColor, cornerRadiusDp, strokeWidthDp, strokeColor)
        return RippleDrawable(ColorStateList.valueOf(rippleColor), base, base)
    }

    fun circleBox(fillColor: Int): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(fillColor)
        }
    }

    fun circleRipple(context: Context, rippleColor: Int = VoxColors.withAlpha(VoxColors.RoyalBlue, 0.16f)): RippleDrawable {
        val mask = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(VoxColors.White)
        }
        return RippleDrawable(ColorStateList.valueOf(rippleColor), null, mask)
    }

    fun dividerLine(context: Context, color: Int = VoxColors.Divider): View {
        return View(context).apply {
            setBackgroundColor(color)
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                dp(context, 1f).coerceAtLeast(1)
            )
        }
    }
}
