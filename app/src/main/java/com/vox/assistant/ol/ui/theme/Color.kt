package com.vox.assistant.ol.ui.theme

object VoxColors {
    const val Background: Int = 0xFFF8F9FA.toInt()
    const val Surface: Int = 0xFFFFFFFF.toInt()
    const val SurfaceSubtle: Int = 0xFFF3F6FC.toInt()
    const val RoyalBlue: Int = 0xFF2563EB.toInt()
    const val RoyalBlueDark: Int = 0xFF1D4ED8.toInt()
    const val SoftBlueBg: Int = 0xFFEFF6FF.toInt()
    const val SoftBlueBorder: Int = 0xFFBFDBFE.toInt()
    const val EmeraldGreen: Int = 0xFF16A34A.toInt()
    const val SoftGreenBg: Int = 0xFFE6F7ED.toInt()
    const val Amber: Int = 0xFFD97706.toInt()
    const val SoftAmberBg: Int = 0xFFFEF3C7.toInt()
    const val CoralRed: Int = 0xFFDC2626.toInt()
    const val SoftRedBg: Int = 0xFFFEE2E2.toInt()
    const val TextPrimary: Int = 0xFF111827.toInt()
    const val TextSecondary: Int = 0xFF6B7280.toInt()
    const val Divider: Int = 0xFFE5E7EB.toInt()
    const val CardBorder: Int = 0xFFEDF0F4.toInt()
    const val SliderTrack: Int = 0xFFE2E8F0.toInt()
    const val White: Int = 0xFFFFFFFF.toInt()
    const val Transparent: Int = 0x00000000

    fun withAlpha(color: Int, alphaFraction: Float): Int {
        val alpha = (alphaFraction.coerceIn(0f, 1f) * 255f).toInt()
        return (alpha shl 24) or (color and 0x00FFFFFF)
    }
}
