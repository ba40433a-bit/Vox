package com.vox.assistant.ol.ui.theme

import android.graphics.Typeface
import android.util.TypedValue
import android.widget.TextView

data class VoxTextStyle(
    val sizeSp: Float,
    val typeface: Typeface,
    val letterSpacing: Float = 0f
)

object VoxTypography {
    private val sansRegular = Typeface.create("sans-serif", Typeface.NORMAL)
    private val sansMedium = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    private val sansBold = Typeface.create("sans-serif", Typeface.BOLD)

    val DisplaySmall = VoxTextStyle(28f, sansBold, -0.02f)
    val HeadlineSmall = VoxTextStyle(22f, sansBold, -0.015f)
    val TitleMedium = VoxTextStyle(16f, sansMedium, -0.005f)
    val TitleSmall = VoxTextStyle(14f, sansMedium, 0f)
    val BodyLarge = VoxTextStyle(15f, sansRegular, 0f)
    val BodyMedium = VoxTextStyle(13f, sansRegular, 0f)
    val LabelLarge = VoxTextStyle(13f, sansMedium, 0f)
    val LabelMedium = VoxTextStyle(12f, sansMedium, 0.015f)
    val LabelSmall = VoxTextStyle(11f, sansMedium, 0.06f)
}

fun TextView.applyStyle(style: VoxTextStyle, color: Int, overrideSizeSp: Float? = null) {
    setTextSize(TypedValue.COMPLEX_UNIT_SP, overrideSizeSp ?: style.sizeSp)
    typeface = style.typeface
    letterSpacing = style.letterSpacing
    setTextColor(color)
}
