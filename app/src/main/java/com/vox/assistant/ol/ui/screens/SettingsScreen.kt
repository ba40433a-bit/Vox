package com.vox.assistant.ol.ui.screens

import android.app.AlertDialog
import android.content.Context
import android.content.res.ColorStateList
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import com.vox.assistant.ol.R
import com.vox.assistant.ol.data.OfflineLanguageOption
import com.vox.assistant.ol.data.VoxPreferences
import com.vox.assistant.ol.data.WakePhraseOption
import com.vox.assistant.ol.service.DeviceCapabilities
import com.vox.assistant.ol.ui.components.BadgeTone
import com.vox.assistant.ol.ui.components.StatusBadgeView
import com.vox.assistant.ol.ui.components.VoxSliderView
import com.vox.assistant.ol.ui.components.createVoxSwitch
import com.vox.assistant.ol.ui.components.createWhiteCard
import com.vox.assistant.ol.ui.components.setCheckedSilently
import com.vox.assistant.ol.ui.theme.VoxColors
import com.vox.assistant.ol.ui.theme.VoxTypography
import com.vox.assistant.ol.ui.theme.VoxUi
import com.vox.assistant.ol.ui.theme.applyStyle

private val SPEECH_RATE_OPTIONS = listOf(0.85f, 1.0f, 1.25f, 1.5f)

class SettingsScreenView(
    context: Context,
    private val onToggleWakeWord: (Boolean) -> Unit,
    private val onSensitivityChange: (Float) -> Unit,
    private val onWakePhraseChange: (WakePhraseOption) -> Unit,
    private val onOfflineLanguageChange: (OfflineLanguageOption) -> Unit,
    private val onVoiceReplyToggle: (Boolean) -> Unit,
    private val onReplyVolumeChange: (Float) -> Unit,
    private val onSpeechRateChange: (Float) -> Unit,
    private val onTestVoiceFeedback: () -> Unit,
    private val onOpenAccessibilitySettings: () -> Unit = {},
    private val onOpenBatterySettings: () -> Unit,
    private val onOpenAppSettings: () -> Unit,
    private val onRequestMicPermission: () -> Unit,
    private val onClearHistory: () -> Unit,
    private val onBack: () -> Unit,
    private val onOpenWakeCalibration: () -> Unit = {},
    private val onOpenModelStatus: () -> Unit = {}
) : FrameLayout(context) {

    private var latestPreferences = VoxPreferences()
    private var latestCapabilities = DeviceCapabilities()
    private var latestLogCount = 0

    private val wakeWordSwitch: Switch
    private val sensitivityLabel: TextView
    private val sensitivitySlider: VoxSliderView
    private val wakePhraseValue: TextView
    private val wakeCalibrationRowHolder: ValueRowHolder

    private val engineBadge: StatusBadgeView
    private val readinessNoteView: TextView
    private val languageValue: TextView
    private val modelStatusRowHolder: ValueRowHolder

    private val batteryBadge: StatusBadgeView
    private val accessibilityRowHolder: ValueRowHolder
    private val micRowHolder: ValueRowHolder
    private val backgroundRowHolder: ValueRowHolder

    private val voiceReplySwitch: Switch
    private val replyVolumeLabel: TextView
    private val replyVolumeSlider: VoxSliderView
    private val speechRateValue: TextView

    private val clearHistoryRowHolder: ValueRowHolder

    init {
        setBackgroundColor(VoxColors.Background)

        val scrollView = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
        }
        val column = BoundedColumnLayout(context, VoxUi.dp(context, 640f)).apply {
            orientation = LinearLayout.VERTICAL
            val padH = VoxUi.dp(context, 20f)
            val padV = VoxUi.dp(context, 14f)
            setPadding(padH, padV, padH, VoxUi.dp(context, 34f))
        }

        // Top Bar
        val topBar = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, VoxUi.dp(context, 4f), 0, VoxUi.dp(context, 2f))
        }
        val backButton = ImageButton(context).apply {
            setImageResource(R.drawable.ic_vox_back)
            imageTintList = ColorStateList.valueOf(VoxColors.RoyalBlue)
            background = VoxUi.circleRipple(context)
            contentDescription = context.getString(R.string.cd_back)
            val size = VoxUi.dp(context, 48f)
            layoutParams = LinearLayout.LayoutParams(size, size)
            scaleType = ImageView.ScaleType.CENTER_INSIDE
            val inset = VoxUi.dp(context, 12f)
            setPadding(inset, inset, inset, inset)
            setOnClickListener { onBack() }
        }
        val titleCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
        }
        val titleView = TextView(context).apply {
            text = "Voice Command Settings"
            applyStyle(VoxTypography.HeadlineSmall, VoxColors.TextPrimary, overrideSizeSp = 21f)
        }
        val subtitleView = TextView(context).apply {
            text = "Background & Offline Controls"
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary)
        }
        titleCol.addView(titleView)
        titleCol.addView(subtitleView)
        topBar.addView(backButton)
        topBar.addView(titleCol, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { marginStart = VoxUi.dp(context, 6f) })
        column.addView(topBar, sectionSpacingParams())

        // Section 1: WAKE WORD & MIC
        val wakeSection = createSectionCard("WAKE WORD & MIC")
        wakeWordSwitch = createVoxSwitch(context, onToggleWakeWord)
        wakeSection.addView(createToggleRow("Wake Word Detection", wakeWordSwitch))
        wakeSection.addView(VoxUi.dividerLine(context))

        val sensHolder = createSliderRow("Far-Field Sensitivity (85%)", 0.2f, 1.0f, onSensitivityChange)
        sensitivityLabel = sensHolder.first
        sensitivitySlider = sensHolder.second
        wakeSection.addView(sensHolder.third)
        wakeSection.addView(VoxUi.dividerLine(context))

        val phraseHolder = createValueRow("Wake Phrase", showChevron = false) {
            onWakePhraseChange(WakePhraseOption.HEY_VOX)
        }
        wakePhraseValue = phraseHolder.valueView
        wakeSection.addView(phraseHolder.row)
        wakeSection.addView(VoxUi.dividerLine(context))

        wakeCalibrationRowHolder = createValueRow("Wake-Word Calibration", showChevron = true) {
            onOpenWakeCalibration()
        }
        wakeSection.addView(wakeCalibrationRowHolder.row)
        column.addView(wakeSection, sectionSpacingParams())

        // Section 2: OFFLINE CAPABILITIES
        val offlineSection = createSectionCard("OFFLINE CAPABILITIES")
        engineBadge = StatusBadgeView(context)
        val engineRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = VoxUi.dp(context, 48f)
            setPadding(0, VoxUi.dp(context, 10f), 0, VoxUi.dp(context, 10f))
        }
        val engineLabel = TextView(context).apply {
            text = "Offline Voice Recognition"
            applyStyle(VoxTypography.BodyLarge, VoxColors.TextPrimary)
        }
        engineRow.addView(engineLabel, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginEnd = VoxUi.dp(context, 8f)
        })
        engineRow.addView(engineBadge)
        offlineSection.addView(engineRow)
        offlineSection.addView(VoxUi.dividerLine(context))

        val langHolder = createValueRow("Offline Language", showChevron = true) {
            showChoiceDialog(
                title = "Offline Language",
                options = OfflineLanguageOption.entries.map { it.label },
                selected = latestPreferences.offlineLanguage.label
            ) { selected ->
                onOfflineLanguageChange(OfflineLanguageOption.fromLabel(selected))
            }
        }
        languageValue = langHolder.valueView
        offlineSection.addView(langHolder.row)
        offlineSection.addView(VoxUi.dividerLine(context))

        modelStatusRowHolder = createValueRow("Built-in Speech Engine", showChevron = true) {
            onOpenModelStatus()
        }
        offlineSection.addView(modelStatusRowHolder.row)
        offlineSection.addView(VoxUi.dividerLine(context))

        readinessNoteView = TextView(context).apply {
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary, overrideSizeSp = 12f)
            setPadding(0, VoxUi.dp(context, 10f), 0, VoxUi.dp(context, 4f))
        }
        offlineSection.addView(readinessNoteView)
        column.addView(offlineSection, sectionSpacingParams())

        // Section 3: BACKGROUND PERMISSIONS
        val permSection = createSectionCard("BACKGROUND PERMISSIONS")
        batteryBadge = StatusBadgeView(context)
        val batteryRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            isClickable = true
            isFocusable = true
            minimumHeight = VoxUi.dp(context, 48f)
            background = VoxUi.roundedRippleBox(context, VoxColors.Transparent, 8f)
            setPadding(0, VoxUi.dp(context, 10f), 0, VoxUi.dp(context, 10f))
            setOnClickListener { onOpenBatterySettings() }
        }
        val batteryLabel = TextView(context).apply {
            text = "Battery Optimization"
            applyStyle(VoxTypography.BodyLarge, VoxColors.TextPrimary)
        }
        val batteryChevron = ImageView(context).apply {
            setImageResource(R.drawable.ic_vox_chevron_right)
            imageTintList = ColorStateList.valueOf(VoxColors.TextSecondary)
            contentDescription = null
        }
        batteryRow.addView(batteryLabel, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        batteryRow.addView(batteryBadge)
        batteryRow.addView(batteryChevron, LinearLayout.LayoutParams(VoxUi.dp(context, 18f), VoxUi.dp(context, 18f)).apply {
            marginStart = VoxUi.dp(context, 6f)
        })
        permSection.addView(batteryRow)
        permSection.addView(VoxUi.dividerLine(context))

        micRowHolder = createValueRow("Microphone Access", showChevron = false) {
            if (latestCapabilities.hasMicPermission) onOpenAppSettings() else onRequestMicPermission()
        }
        permSection.addView(micRowHolder.row)
        permSection.addView(VoxUi.dividerLine(context))

        backgroundRowHolder = createValueRow("Run in Background", showChevron = true) {
            onOpenAppSettings()
        }
        permSection.addView(backgroundRowHolder.row)
        permSection.addView(VoxUi.dividerLine(context))

        accessibilityRowHolder = createValueRow("UI Control (Accessibility)", showChevron = true) {
            onOpenAccessibilitySettings()
        }
        permSection.addView(accessibilityRowHolder.row)
        column.addView(permSection, sectionSpacingParams())

        // Section 4: VOICE FEEDBACK
        val feedbackSection = createSectionCard("VOICE FEEDBACK")
        voiceReplySwitch = createVoxSwitch(context, onVoiceReplyToggle)
        feedbackSection.addView(createToggleRow("Spoken Replies", voiceReplySwitch))
        feedbackSection.addView(VoxUi.dividerLine(context))

        val volHolder = createSliderRow("Voice Reply Volume (75%)", 0f, 1f, onReplyVolumeChange)
        replyVolumeLabel = volHolder.first
        replyVolumeSlider = volHolder.second
        feedbackSection.addView(volHolder.third)
        feedbackSection.addView(VoxUi.dividerLine(context))

        val rateHolder = createValueRow("Speech Rate", showChevron = true) {
            showChoiceDialog(
                title = "Speech Rate",
                options = SPEECH_RATE_OPTIONS.map { "${it}x" },
                selected = "${latestPreferences.speechRate}x"
            ) { selected ->
                val parsed = selected.removeSuffix("x").toFloatOrNull() ?: 1.0f
                onSpeechRateChange(parsed)
            }
        }
        speechRateValue = rateHolder.valueView
        feedbackSection.addView(rateHolder.row)

        val testBtn = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            isClickable = true
            isFocusable = true
            minimumHeight = VoxUi.dp(context, 48f)
            background = VoxUi.roundedRippleBox(
                context = context,
                fillColor = VoxColors.Surface,
                cornerRadiusDp = 12f,
                strokeWidthDp = 1f,
                strokeColor = VoxColors.SoftBlueBorder
            )
            setOnClickListener { onTestVoiceFeedback() }
        }
        val testIcon = ImageView(context).apply {
            setImageResource(R.drawable.ic_vox_volume_up)
            imageTintList = ColorStateList.valueOf(VoxColors.RoyalBlue)
            contentDescription = context.getString(R.string.cd_test_voice)
        }
        val testLabel = TextView(context).apply {
            text = "Test Voice Reply"
            applyStyle(VoxTypography.LabelLarge, VoxColors.RoyalBlue)
        }
        testBtn.addView(testIcon, LinearLayout.LayoutParams(VoxUi.dp(context, 18f), VoxUi.dp(context, 18f)))
        testBtn.addView(testLabel, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { marginStart = VoxUi.dp(context, 8f) })
        feedbackSection.addView(testBtn, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            VoxUi.dp(context, 48f)
        ).apply { topMargin = VoxUi.dp(context, 6f) })
        column.addView(feedbackSection, sectionSpacingParams())

        // Section 5: COMMAND HISTORY
        val historySection = createSectionCard("COMMAND HISTORY")
        clearHistoryRowHolder = createValueRow("Clear Logged Commands", showChevron = false) {
            if (latestLogCount > 0) onClearHistory()
        }
        historySection.addView(clearHistoryRowHolder.row)
        column.addView(historySection)

        scrollView.addView(
            column,
            LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT, Gravity.CENTER_HORIZONTAL)
        )
        addView(scrollView, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
    }

    fun render(
        preferences: VoxPreferences,
        capabilities: DeviceCapabilities,
        isServiceRunning: Boolean,
        logCount: Int
    ) {
        latestPreferences = preferences
        latestCapabilities = capabilities
        latestLogCount = logCount

        wakeWordSwitch.setCheckedSilently(preferences.alwaysListening && isServiceRunning)
        sensitivityLabel.text = "Far-Field Sensitivity (${(preferences.sensitivity * 100).toInt()}%)"
        sensitivitySlider.setValue(preferences.sensitivity)
        wakePhraseValue.text = preferences.wakePhrase.label
        wakeCalibrationRowHolder.update(
            value = if (capabilities.wakeReadinessDetail.startsWith("Validated")) "Validated" else "Manage",
            showChevron = true
        )

        when {
            capabilities.isOnDeviceSpeechAvailable -> engineBadge.setStatus("Built-in Ready", BadgeTone.GREEN)
            capabilities.isAnySpeechAvailable -> engineBadge.setStatus("Ready", BadgeTone.GREEN)
            else -> engineBadge.setStatus("Unavailable", BadgeTone.AMBER)
        }
        languageValue.text = preferences.offlineLanguage.label
        modelStatusRowHolder.update(
            value = if (capabilities.isOnDeviceSpeechAvailable) "Whisper MIT" else "Details",
            showChevron = true
        )
        readinessNoteView.text = buildString {
            append("Speech Engine: ").append(capabilities.sttReadinessDetail).append('\n')
            append("Wake Word: ").append(capabilities.wakeReadinessDetail).append('\n')
            append("Speaker Auth: ").append(capabilities.speakerReadinessDetail)
        }

        if (capabilities.isBatteryUnrestricted) {
            batteryBadge.setStatus("Unrestricted", BadgeTone.GREEN)
        } else {
            batteryBadge.setStatus("Optimized", BadgeTone.AMBER)
        }

        micRowHolder.update(
            value = if (capabilities.hasMicPermission) "Granted" else "Tap to Grant",
            showChevron = !capabilities.hasMicPermission
        )
        backgroundRowHolder.update(
            value = if (capabilities.hasNotificationPermission) "Allowed" else "Allow Notifications",
            showChevron = true
        )
        accessibilityRowHolder.update(
            value = capabilities.accessibilityStatusLabel,
            showChevron = true
        )

        voiceReplySwitch.setCheckedSilently(preferences.voiceReplyEnabled)
        replyVolumeLabel.text = "Voice Reply Volume (${(preferences.replyVolume * 100).toInt()}%)"
        replyVolumeSlider.setValue(preferences.replyVolume)
        speechRateValue.text = "${preferences.speechRate}x"

        clearHistoryRowHolder.update(
            value = if (logCount == 0) "Empty" else "$logCount saved",
            showChevron = logCount > 0
        )
    }

    private fun createSectionCard(title: String): LinearLayout {
        val card = createWhiteCard(context).apply {
            setPadding(VoxUi.dp(context, 16f), VoxUi.dp(context, 14f), VoxUi.dp(context, 16f), VoxUi.dp(context, 14f))
        }
        val titleView = TextView(context).apply {
            text = title
            applyStyle(VoxTypography.LabelSmall, VoxColors.TextSecondary)
            setPadding(0, 0, 0, VoxUi.dp(context, 6f))
        }
        card.addView(titleView)
        return card
    }

    private fun createToggleRow(labelText: String, switchView: Switch): View {
        return LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = VoxUi.dp(context, 48f)
            setPadding(0, VoxUi.dp(context, 4f), 0, VoxUi.dp(context, 4f))
            val label = TextView(context).apply {
                text = labelText
                applyStyle(VoxTypography.BodyLarge, VoxColors.TextPrimary)
            }
            addView(label, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = VoxUi.dp(context, 12f)
            })
            addView(switchView)
        }
    }

    private fun createSliderRow(
        initialLabel: String,
        minVal: Float,
        maxVal: Float,
        onChange: (Float) -> Unit
    ): Triple<TextView, VoxSliderView, LinearLayout> {
        val label = TextView(context).apply {
            text = initialLabel
            applyStyle(VoxTypography.BodyLarge, VoxColors.TextPrimary)
        }
        val slider = VoxSliderView(context, minVal, maxVal, onChange)
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, VoxUi.dp(context, 8f), 0, VoxUi.dp(context, 8f))
            addView(label)
            addView(slider, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ))
        }
        return Triple(label, slider, container)
    }

    private fun createValueRow(
        labelText: String,
        showChevron: Boolean,
        onClick: () -> Unit
    ): ValueRowHolder {
        val row = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            isClickable = true
            isFocusable = true
            minimumHeight = VoxUi.dp(context, 48f)
            background = VoxUi.roundedRippleBox(context, VoxColors.Transparent, 8f)
            setPadding(0, VoxUi.dp(context, 12f), 0, VoxUi.dp(context, 12f))
            setOnClickListener { onClick() }
        }
        val label = TextView(context).apply {
            text = labelText
            applyStyle(VoxTypography.BodyLarge, VoxColors.TextPrimary)
        }
        val value = TextView(context).apply {
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary)
        }
        val chevron = ImageView(context).apply {
            setImageResource(R.drawable.ic_vox_chevron_right)
            imageTintList = ColorStateList.valueOf(VoxColors.TextSecondary)
            contentDescription = null
            visibility = if (showChevron) View.VISIBLE else View.GONE
        }
        row.addView(label, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginEnd = VoxUi.dp(context, 8f)
        })
        row.addView(value)
        row.addView(chevron, LinearLayout.LayoutParams(VoxUi.dp(context, 18f), VoxUi.dp(context, 18f)).apply {
            marginStart = VoxUi.dp(context, 4f)
        })
        return ValueRowHolder(row, value, chevron)
    }

    private fun showChoiceDialog(
        title: String,
        options: List<String>,
        selected: String,
        onSelect: (String) -> Unit
    ) {
        val listBox = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            val pad = VoxUi.dp(context, 16f)
            setPadding(pad, VoxUi.dp(context, 8f), pad, VoxUi.dp(context, 8f))
        }
        val dialog = AlertDialog.Builder(context)
            .setTitle(title)
            .setView(listBox)
            .setNegativeButton("Close", null)
            .create()

        options.forEach { option ->
            val isSelected = option == selected
            val row = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                minimumHeight = VoxUi.dp(context, 48f)
                setPadding(VoxUi.dp(context, 12f), 0, VoxUi.dp(context, 12f), 0)
                background = VoxUi.roundedRippleBox(
                    context = context,
                    fillColor = if (isSelected) VoxColors.SoftBlueBg else VoxColors.Surface,
                    cornerRadiusDp = 10f
                )
                setOnClickListener {
                    onSelect(option)
                    dialog.dismiss()
                }
            }
            val label = TextView(context).apply {
                text = option
                applyStyle(VoxTypography.BodyLarge, if (isSelected) VoxColors.RoyalBlue else VoxColors.TextPrimary)
            }
            row.addView(label, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            if (isSelected) {
                val check = ImageView(context).apply {
                    setImageResource(R.drawable.ic_vox_check)
                    imageTintList = ColorStateList.valueOf(VoxColors.RoyalBlue)
                    contentDescription = "Selected"
                }
                row.addView(check, LinearLayout.LayoutParams(VoxUi.dp(context, 18f), VoxUi.dp(context, 18f)))
            }
            listBox.addView(row, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                VoxUi.dp(context, 48f)
            ).apply { bottomMargin = VoxUi.dp(context, 4f) })
        }
        dialog.show()
    }

    private fun sectionSpacingParams(): LinearLayout.LayoutParams {
        return LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            bottomMargin = VoxUi.dp(context, 16f)
        }
    }

    private class ValueRowHolder(
        val row: LinearLayout,
        val valueView: TextView,
        private val chevron: ImageView
    ) {
        fun update(value: String, showChevron: Boolean) {
            valueView.text = value
            chevron.visibility = if (showChevron) View.VISIBLE else View.GONE
        }
    }
}
