package com.vox.assistant.ol.ui.screens

import android.content.Context
import android.content.res.ColorStateList
import android.text.format.DateUtils
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import com.vox.assistant.ol.R
import com.vox.assistant.ol.data.CommandLogEntity
import com.vox.assistant.ol.data.VoxPreferences
import com.vox.assistant.ol.service.ContinuousSessionState
import com.vox.assistant.ol.service.DeviceCapabilities
import com.vox.assistant.ol.service.PendingConfirmationUi
import com.vox.assistant.ol.ui.components.BadgeTone
import com.vox.assistant.ol.ui.components.StatusBadgeView
import com.vox.assistant.ol.ui.components.VoxSliderView
import com.vox.assistant.ol.ui.components.VoxWaveformView
import com.vox.assistant.ol.ui.components.createVoxSwitch
import com.vox.assistant.ol.ui.components.createWhiteCard
import com.vox.assistant.ol.ui.components.setCheckedSilently
import com.vox.assistant.ol.ui.theme.VoxColors
import com.vox.assistant.ol.ui.theme.VoxTypography
import com.vox.assistant.ol.ui.theme.VoxUi
import com.vox.assistant.ol.ui.theme.applyStyle

class HomeDashboardView(
    context: Context,
    private val onToggleAlwaysListening: (Boolean) -> Unit,
    private val onSensitivityChange: (Float) -> Unit,
    private val onRequestMicPermission: () -> Unit,
    private val onSpeakCommand: () -> Unit,
    private val onQuickCommand: (String) -> Unit,
    private val onConfirmPending: () -> Unit = {},
    private val onCancelPending: () -> Unit = {},
    private val onClearLogs: () -> Unit,
    private val onDismissBanner: () -> Unit,
    private val onOpenAccessibilitySettings: () -> Unit = {},
    private val onOpenSettings: () -> Unit
) : FrameLayout(context) {

    private var latestCapabilities = DeviceCapabilities()
    private var latestTorchOn = false
    private var lastRenderedLogSignature: Int = -1

    private val bannerCard: LinearLayout
    private val bannerText: TextView
    private val confirmationCard: LinearLayout
    private val confirmationDetailView: TextView

    private val waveformView = VoxWaveformView(context, strokeWidthDp = 5.5f)
    private val heroSubtitleView: TextView
    private val speakButton: LinearLayout
    private val speakButtonLabel: TextView

    private val engineRow: StatusRowHolder
    private val serviceRow: StatusRowHolder
    private val micRow: StatusRowHolder
    private val accessibilityRow: StatusRowHolder

    private val wakeSubtitleView: TextView
    private val alwaysListeningSwitch: Switch
    private val sensitivityLabelView: TextView
    private val sensitivitySlider: VoxSliderView

    private val flashlightIconView: ImageView
    private val flashlightLabelView: TextView

    private val clearLogsButton: ImageButton
    private val logsListContainer: LinearLayout

    init {
        setBackgroundColor(VoxColors.Background)

        val scrollView = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
        }
        val contentColumn = BoundedColumnLayout(context, VoxUi.dp(context, 640f)).apply {
            orientation = LinearLayout.VERTICAL
            val padH = VoxUi.dp(context, 20f)
            val padV = VoxUi.dp(context, 14f)
            setPadding(padH, padV, padH, VoxUi.dp(context, 34f))
        }

        // Top Header
        val headerRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, VoxUi.dp(context, 4f), 0, VoxUi.dp(context, 2f))
        }
        val titleCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
        }
        val appTitle = TextView(context).apply {
            text = context.getString(R.string.app_name)
            applyStyle(VoxTypography.HeadlineSmall, VoxColors.TextPrimary)
        }
        val systemBadge = StatusBadgeView(context).apply {
            setStatus(context.getString(R.string.badge_system_service), BadgeTone.GREEN)
        }
        titleCol.addView(appTitle)
        titleCol.addView(systemBadge, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = VoxUi.dp(context, 4f) })

        val settingsButton = ImageButton(context).apply {
            setImageResource(R.drawable.ic_vox_settings)
            imageTintList = ColorStateList.valueOf(VoxColors.TextPrimary)
            background = VoxUi.circleRipple(context)
            contentDescription = context.getString(R.string.cd_open_settings)
            val size = VoxUi.dp(context, 48f)
            layoutParams = LinearLayout.LayoutParams(size, size)
            scaleType = ImageView.ScaleType.CENTER_INSIDE
            val inset = VoxUi.dp(context, 12f)
            setPadding(inset, inset, inset, inset)
            setOnClickListener { onOpenSettings() }
        }
        headerRow.addView(titleCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        headerRow.addView(settingsButton)
        contentColumn.addView(headerRow, cardSpacingParams())

        // Status Banner
        bannerText = TextView(context).apply {
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextPrimary)
        }
        val dismissBtn = ImageButton(context).apply {
            setImageResource(R.drawable.ic_vox_close)
            imageTintList = ColorStateList.valueOf(VoxColors.TextSecondary)
            background = VoxUi.circleRipple(context)
            contentDescription = "Dismiss notice"
            val size = VoxUi.dp(context, 48f)
            layoutParams = LinearLayout.LayoutParams(size, size)
            scaleType = ImageView.ScaleType.CENTER_INSIDE
            val inset = VoxUi.dp(context, 15f)
            setPadding(inset, inset, inset, inset)
            setOnClickListener { onDismissBanner() }
        }
        bannerCard = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            background = VoxUi.roundedBox(
                context = context,
                fillColor = VoxColors.SoftAmberBg,
                cornerRadiusDp = 14f,
                strokeWidthDp = 1f,
                strokeColor = VoxColors.withAlpha(VoxColors.Amber, 0.28f)
            )
            setPadding(VoxUi.dp(context, 14f), VoxUi.dp(context, 6f), VoxUi.dp(context, 6f), VoxUi.dp(context, 6f))
            addView(bannerText, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(dismissBtn)
        }
        contentColumn.addView(bannerCard, cardSpacingParams())

        // On-Device Sensitive Action Confirmation Card
        val confirmationTitleView = TextView(context).apply {
            text = "Device Confirmation Required"
            applyStyle(VoxTypography.TitleSmall, VoxColors.TextPrimary)
        }
        confirmationDetailView = TextView(context).apply {
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary)
        }
        val cancelConfirmBtn = TextView(context).apply {
            text = "Cancel"
            gravity = Gravity.CENTER
            isClickable = true
            isFocusable = true
            contentDescription = "Cancel pending sensitive command"
            minimumHeight = VoxUi.dp(context, 48f)
            setPadding(VoxUi.dp(context, 16f), 0, VoxUi.dp(context, 16f), 0)
            applyStyle(VoxTypography.LabelLarge, VoxColors.TextPrimary)
            background = VoxUi.roundedRippleBox(
                context = context,
                fillColor = VoxColors.Surface,
                cornerRadiusDp = 12f,
                strokeWidthDp = 1f,
                strokeColor = VoxColors.CardBorder
            )
            setOnClickListener { onCancelPending() }
        }
        val acceptConfirmBtn = TextView(context).apply {
            text = "Confirm"
            gravity = Gravity.CENTER
            isClickable = true
            isFocusable = true
            contentDescription = "Confirm pending sensitive command"
            minimumHeight = VoxUi.dp(context, 48f)
            setPadding(VoxUi.dp(context, 18f), 0, VoxUi.dp(context, 18f), 0)
            applyStyle(VoxTypography.LabelLarge, VoxColors.White)
            background = VoxUi.roundedRippleBox(
                context = context,
                fillColor = VoxColors.RoyalBlue,
                cornerRadiusDp = 12f,
                rippleColor = VoxColors.withAlpha(VoxColors.White, 0.24f)
            )
            setOnClickListener { onConfirmPending() }
        }
        val confirmActionsRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
            addView(cancelConfirmBtn, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                VoxUi.dp(context, 48f)
            ))
            addView(acceptConfirmBtn, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                VoxUi.dp(context, 48f)
            ).apply { marginStart = VoxUi.dp(context, 10f) })
        }
        confirmationCard = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            background = VoxUi.roundedBox(
                context = context,
                fillColor = VoxColors.SoftBlueBg,
                cornerRadiusDp = 14f,
                strokeWidthDp = 1f,
                strokeColor = VoxColors.SoftBlueBorder
            )
            setPadding(VoxUi.dp(context, 16f), VoxUi.dp(context, 14f), VoxUi.dp(context, 16f), VoxUi.dp(context, 14f))
            addView(confirmationTitleView)
            addView(confirmationDetailView, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = VoxUi.dp(context, 4f) })
            addView(confirmActionsRow, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = VoxUi.dp(context, 12f) })
        }
        contentColumn.addView(confirmationCard, cardSpacingParams())

        // Hero Waveform Card
        val heroCard = createWhiteCard(context).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(VoxUi.dp(context, 20f), VoxUi.dp(context, 20f), VoxUi.dp(context, 20f), VoxUi.dp(context, 20f))
        }
        heroCard.addView(
            waveformView,
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, VoxUi.dp(context, 74f)).apply {
                marginStart = VoxUi.dp(context, 16f)
                marginEnd = VoxUi.dp(context, 16f)
            }
        )
        heroSubtitleView = TextView(context).apply {
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary)
            gravity = Gravity.CENTER
        }
        heroCard.addView(heroSubtitleView, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = VoxUi.dp(context, 10f) })

        speakButtonLabel = TextView(context).apply {
            applyStyle(VoxTypography.LabelLarge, VoxColors.White)
        }
        val micIcon = ImageView(context).apply {
            setImageResource(R.drawable.ic_vox_mic)
            imageTintList = ColorStateList.valueOf(VoxColors.White)
            contentDescription = context.getString(R.string.cd_speak_command)
        }
        speakButton = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            isClickable = true
            isFocusable = true
            minimumHeight = VoxUi.dp(context, 48f)
            setPadding(VoxUi.dp(context, 20f), 0, VoxUi.dp(context, 20f), 0)
            background = VoxUi.roundedRippleBox(
                context = context,
                fillColor = VoxColors.RoyalBlue,
                cornerRadiusDp = 14f,
                rippleColor = VoxColors.withAlpha(VoxColors.White, 0.24f)
            )
            addView(micIcon, LinearLayout.LayoutParams(VoxUi.dp(context, 19f), VoxUi.dp(context, 19f)))
            addView(speakButtonLabel, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { marginStart = VoxUi.dp(context, 8f) })
            setOnClickListener {
                if (!latestCapabilities.hasMicPermission) {
                    onRequestMicPermission()
                } else {
                    onSpeakCommand()
                }
            }
        }
        heroCard.addView(speakButton, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            VoxUi.dp(context, 48f)
        ).apply { topMargin = VoxUi.dp(context, 16f) })
        contentColumn.addView(heroCard, cardSpacingParams())

        // Status rows
        engineRow = createStatusRow("Offline Engine") { onOpenSettings() }
        contentColumn.addView(engineRow.card, cardSpacingParams())

        serviceRow = createStatusRow("Background Service") {
            onToggleAlwaysListening(!alwaysListeningSwitch.isChecked)
        }
        contentColumn.addView(serviceRow.card, cardSpacingParams())

        micRow = createStatusRow("Far-Field Mic") {
            if (!latestCapabilities.hasMicPermission) onRequestMicPermission()
        }
        contentColumn.addView(micRow.card, cardSpacingParams())

        accessibilityRow = createStatusRow("UI Control (Accessibility)") {
            onOpenAccessibilitySettings()
        }
        contentColumn.addView(accessibilityRow.card, cardSpacingParams())

        // Always Listening + Sensitivity Card
        val wakeCard = createWhiteCard(context).apply {
            val pad = VoxUi.dp(context, 16f)
            setPadding(pad, pad, pad, pad)
        }
        val wakeHeaderRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val wakeTextCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
        }
        val wakeTitleView = TextView(context).apply {
            text = "Always Listening (Wake Word)"
            applyStyle(VoxTypography.TitleMedium, VoxColors.TextPrimary, overrideSizeSp = 15f)
        }
        wakeSubtitleView = TextView(context).apply {
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary)
        }
        wakeTextCol.addView(wakeTitleView)
        wakeTextCol.addView(wakeSubtitleView)
        alwaysListeningSwitch = createVoxSwitch(context, onToggleAlwaysListening)
        wakeHeaderRow.addView(wakeTextCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginEnd = VoxUi.dp(context, 12f)
        })
        wakeHeaderRow.addView(alwaysListeningSwitch)
        wakeCard.addView(wakeHeaderRow)

        val divider = VoxUi.dividerLine(context)
        wakeCard.addView(divider, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            VoxUi.dp(context, 1f).coerceAtLeast(1)
        ).apply {
            topMargin = VoxUi.dp(context, 10f)
            bottomMargin = VoxUi.dp(context, 10f)
        })

        sensitivityLabelView = TextView(context).apply {
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary)
        }
        sensitivitySlider = VoxSliderView(context, 0.2f, 1.0f, onSensitivityChange).apply {
            setSliderTag("sensitivity_slider")
        }
        wakeCard.addView(sensitivityLabelView)
        wakeCard.addView(sensitivitySlider, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        contentColumn.addView(wakeCard, cardSpacingParams())

        // Quick Offline Commands Card
        val quickCard = createWhiteCard(context).apply {
            val pad = VoxUi.dp(context, 16f)
            setPadding(pad, pad, pad, pad)
        }
        val quickTitle = TextView(context).apply {
            text = "Quick Offline Commands"
            applyStyle(VoxTypography.TitleMedium, VoxColors.TextPrimary, overrideSizeSp = 15f)
        }
        quickCard.addView(quickTitle)

        val chipScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
        }
        val chipRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val torchChip = createQuickChip("Flashlight on", R.drawable.ic_vox_flashlight_on) {
            onQuickCommand(if (latestTorchOn) "Flashlight off" else "Flashlight on")
        }
        flashlightIconView = torchChip.first
        flashlightLabelView = torchChip.second
        chipRow.addView(torchChip.third, chipParams(first = true))
        chipRow.addView(createQuickChip("Set alarm 7:00 AM", R.drawable.ic_vox_alarm) {
            onQuickCommand("Set alarm for 7:00 AM")
        }.third, chipParams())
        chipRow.addView(createQuickChip("What time", R.drawable.ic_vox_schedule) {
            onQuickCommand("What time is it")
        }.third, chipParams())
        chipRow.addView(createQuickChip("Battery status", R.drawable.ic_vox_battery) {
            onQuickCommand("Battery status")
        }.third, chipParams())
        chipRow.addView(createQuickChip("Volume up", R.drawable.ic_vox_volume_up) {
            onQuickCommand("Volume up")
        }.third, chipParams())
        chipRow.addView(createQuickChip("Wi-Fi panel", R.drawable.ic_vox_wifi) {
            onQuickCommand("Open Wi-Fi")
        }.third, chipParams())

        chipScroll.addView(chipRow)
        quickCard.addView(chipScroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = VoxUi.dp(context, 10f) })
        contentColumn.addView(quickCard, cardSpacingParams())

        // Recent Background Actions Card
        val logsCard = createWhiteCard(context).apply {
            val pad = VoxUi.dp(context, 16f)
            setPadding(pad, pad, pad, pad)
        }
        val logsHeaderRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val logsTitle = TextView(context).apply {
            text = "Recent Background Actions"
            applyStyle(VoxTypography.TitleMedium, VoxColors.TextPrimary, overrideSizeSp = 15f)
        }
        clearLogsButton = ImageButton(context).apply {
            setImageResource(R.drawable.ic_vox_delete)
            imageTintList = ColorStateList.valueOf(VoxColors.TextSecondary)
            background = VoxUi.circleRipple(context)
            contentDescription = context.getString(R.string.cd_clear_history)
            val size = VoxUi.dp(context, 48f)
            layoutParams = LinearLayout.LayoutParams(size, size)
            scaleType = ImageView.ScaleType.CENTER_INSIDE
            val inset = VoxUi.dp(context, 14f)
            setPadding(inset, inset, inset, inset)
            setOnClickListener { onClearLogs() }
        }
        logsHeaderRow.addView(logsTitle, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        logsHeaderRow.addView(clearLogsButton)
        logsCard.addView(logsHeaderRow)

        logsListContainer = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
        }
        logsCard.addView(logsListContainer, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = VoxUi.dp(context, 8f) })
        contentColumn.addView(logsCard)

        scrollView.addView(
            contentColumn,
            LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT, Gravity.CENTER_HORIZONTAL)
        )
        addView(scrollView, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
    }

    fun render(
        preferences: VoxPreferences,
        capabilities: DeviceCapabilities,
        isServiceRunning: Boolean,
        isCommandListening: Boolean,
        continuousSessionState: ContinuousSessionState = ContinuousSessionState.IDLE,
        sessionCommandCount: Int = 0,
        audioLevel: Float,
        isTorchOn: Boolean,
        statusBanner: String?,
        pendingConfirmation: PendingConfirmationUi? = null,
        recentLogs: List<CommandLogEntity>
    ) {
        latestCapabilities = capabilities
        latestTorchOn = isTorchOn

        if (statusBanner != null) {
            bannerCard.visibility = View.VISIBLE
            bannerText.text = statusBanner
        } else {
            bannerCard.visibility = View.GONE
        }

        if (pendingConfirmation != null) {
            confirmationCard.visibility = View.VISIBLE
            confirmationDetailView.text = "\"${pendingConfirmation.spokenPhrase}\" — ${pendingConfirmation.reason}"
        } else {
            confirmationCard.visibility = View.GONE
        }

        val inContinuous = continuousSessionState == ContinuousSessionState.CONTINUOUS_ACTIVE ||
            continuousSessionState == ContinuousSessionState.PROCESSING_COMMAND ||
            continuousSessionState == ContinuousSessionState.AWAITING_CONFIRMATION
        val activeAudio = isServiceRunning || isCommandListening || inContinuous
        waveformView.configure(
            isActive = activeAudio,
            audioLevel = audioLevel,
            animateIdle = !activeAudio,
            drawGlow = true
        )

        heroSubtitleView.text = when {
            continuousSessionState == ContinuousSessionState.CONTINUOUS_ACTIVE ->
                "Continuous session active ($sessionCommandCount run) — say \"Off Vox\" to stop"
            continuousSessionState == ContinuousSessionState.PROCESSING_COMMAND ->
                "Processing command…"
            continuousSessionState == ContinuousSessionState.AWAITING_CONFIRMATION ->
                "Awaiting explicit device confirmation"
            continuousSessionState == ContinuousSessionState.ERROR_STOPPED ->
                "Session stopped safely on error"
            isCommandListening -> "Listening for command…"
            isServiceRunning -> "Listening in background for \"${preferences.wakePhrase.label}\"…"
            !capabilities.hasMicPermission -> "Grant mic access to enable voice commands"
            else -> "Service paused"
        }
        heroSubtitleView.setTextColor(if (activeAudio) VoxColors.RoyalBlue else VoxColors.TextSecondary)

        speakButtonLabel.text = when {
            !capabilities.hasMicPermission -> "Enable Microphone"
            inContinuous -> "Stop Session"
            isCommandListening -> "Listening…"
            else -> "Start Session"
        }

        val (engineText, engineTone) = when {
            capabilities.isOnDeviceSpeechAvailable -> "OL Active" to BadgeTone.GREEN
            capabilities.isAnySpeechAvailable -> "Ready" to BadgeTone.GREEN
            else -> "Awaiting OL" to BadgeTone.AMBER
        }
        engineRow.setStatus(engineText, engineTone)

        if (inContinuous) {
            serviceRow.setStatus("Session On", BadgeTone.BLUE)
        } else if (isServiceRunning) {
            serviceRow.setStatus("Running", BadgeTone.GREEN)
        } else {
            serviceRow.setStatus("Stopped", BadgeTone.AMBER)
        }

        val (micText, micTone) = when {
            !capabilities.hasMicPermission -> "Allow Mic" to BadgeTone.AMBER
            isCommandListening -> "Listening" to BadgeTone.BLUE
            isServiceRunning -> "Active" to BadgeTone.GREEN
            else -> "Ready" to BadgeTone.GREEN
        }
        micRow.setStatus(micText, micTone)

        val a11yTone = when {
            capabilities.isAccessibilityConnected -> BadgeTone.GREEN
            capabilities.isAccessibilityEnabled -> BadgeTone.BLUE
            else -> BadgeTone.AMBER
        }
        accessibilityRow.setStatus(capabilities.accessibilityStatusLabel, a11yTone)

        alwaysListeningSwitch.setCheckedSilently(preferences.alwaysListening && isServiceRunning)
        wakeSubtitleView.text = "Phrase: \"${preferences.wakePhrase.label}\""

        val sensitivityPct = (preferences.sensitivity * 100).toInt()
        val sensitivityNote = when {
            sensitivityPct >= 78 -> "Optimal"
            sensitivityPct >= 50 -> "Balanced"
            else -> "Close Range"
        }
        sensitivityLabelView.text = "Wake Word Sensitivity: $sensitivityPct% ($sensitivityNote)"
        sensitivitySlider.setValue(preferences.sensitivity)

        flashlightIconView.setImageResource(
            if (isTorchOn) R.drawable.ic_vox_flashlight_off else R.drawable.ic_vox_flashlight_on
        )
        flashlightLabelView.text = if (isTorchOn) "Flashlight off" else "Flashlight on"

        clearLogsButton.visibility = if (recentLogs.isEmpty()) View.GONE else View.VISIBLE

        val signature = recentLogs.take(8).hashCode()
        if (signature != lastRenderedLogSignature) {
            lastRenderedLogSignature = signature
            renderLogs(recentLogs)
        }
    }

    private fun renderLogs(recentLogs: List<CommandLogEntity>) {
        logsListContainer.removeAllViews()
        if (recentLogs.isEmpty()) {
            val emptyBox = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(0, VoxUi.dp(context, 10f), 0, VoxUi.dp(context, 10f))
            }
            val emptyTitle = TextView(context).apply {
                text = "No commands executed yet"
                applyStyle(VoxTypography.TitleSmall, VoxColors.TextPrimary)
                gravity = Gravity.CENTER
            }
            val emptyBody = TextView(context).apply {
                text = "Use Speak Command or tap a quick command above to run an offline action."
                applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary)
                gravity = Gravity.CENTER
            }
            emptyBox.addView(emptyTitle)
            emptyBox.addView(emptyBody, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = VoxUi.dp(context, 4f) })
            logsListContainer.addView(emptyBox)
            return
        }

        val now = System.currentTimeMillis()
        recentLogs.take(8).forEachIndexed { index, log ->
            if (index > 0) {
                logsListContainer.addView(
                    VoxUi.dividerLine(context, VoxColors.CardBorder),
                    LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        VoxUi.dp(context, 1f).coerceAtLeast(1)
                    ).apply {
                        topMargin = VoxUi.dp(context, 6f)
                        bottomMargin = VoxUi.dp(context, 6f)
                    }
                )
            }
            logsListContainer.addView(createLogRow(log, now))
        }
    }

    private fun createLogRow(log: CommandLogEntity, nowMs: Long): View {
        val relativeTime = DateUtils.getRelativeTimeSpanString(
            log.timestampMillis,
            nowMs,
            DateUtils.MINUTE_IN_MILLIS,
            DateUtils.FORMAT_ABBREV_RELATIVE
        ).toString()

        val row = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.TOP
            setPadding(0, VoxUi.dp(context, 4f), 0, VoxUi.dp(context, 4f))
        }
        val dot = View(context).apply {
            background = VoxUi.circleBox(if (log.succeeded) VoxColors.EmeraldGreen else VoxColors.Amber)
        }
        row.addView(dot, LinearLayout.LayoutParams(VoxUi.dp(context, 7f), VoxUi.dp(context, 7f)).apply {
            topMargin = VoxUi.dp(context, 7f)
        })

        val textCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
        }
        val detail = TextView(context).apply {
            text = "\"${log.spokenPhrase}\" — ${log.resultDetail}"
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextPrimary)
        }
        val meta = TextView(context).apply {
            text = "$relativeTime • ${log.distanceNote}"
            applyStyle(VoxTypography.BodyMedium, VoxColors.TextSecondary, overrideSizeSp = 11.5f)
        }
        textCol.addView(detail)
        textCol.addView(meta, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = VoxUi.dp(context, 2f) })

        row.addView(textCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginStart = VoxUi.dp(context, 10f)
        })
        return row
    }

    private fun createStatusRow(title: String, onClick: () -> Unit): StatusRowHolder {
        val card = createWhiteCard(context, onClick = onClick)
        val inner = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = VoxUi.dp(context, 48f)
            setPadding(VoxUi.dp(context, 16f), VoxUi.dp(context, 14f), VoxUi.dp(context, 16f), VoxUi.dp(context, 14f))
        }
        val dot = View(context)
        val label = TextView(context).apply {
            text = title
            applyStyle(VoxTypography.TitleMedium, VoxColors.TextPrimary, overrideSizeSp = 15f)
        }
        val badge = StatusBadgeView(context)
        inner.addView(dot, LinearLayout.LayoutParams(VoxUi.dp(context, 10f), VoxUi.dp(context, 10f)))
        inner.addView(label, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginStart = VoxUi.dp(context, 12f)
        })
        inner.addView(badge)
        card.addView(inner)
        return StatusRowHolder(card, dot, badge)
    }

    private fun createQuickChip(
        labelText: String,
        iconRes: Int,
        onClick: () -> Unit
    ): Triple<ImageView, TextView, LinearLayout> {
        val icon = ImageView(context).apply {
            setImageResource(iconRes)
            imageTintList = ColorStateList.valueOf(VoxColors.RoyalBlue)
            contentDescription = null
        }
        val textView = TextView(context).apply {
            text = labelText
            applyStyle(VoxTypography.LabelLarge, VoxColors.TextPrimary)
        }
        val chip = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            isClickable = true
            isFocusable = true
            minimumHeight = VoxUi.dp(context, 48f)
            setPadding(VoxUi.dp(context, 14f), 0, VoxUi.dp(context, 14f), 0)
            background = VoxUi.roundedRippleBox(
                context = context,
                fillColor = VoxColors.SurfaceSubtle,
                cornerRadiusDp = 12f,
                strokeWidthDp = 1f,
                strokeColor = VoxColors.CardBorder
            )
            addView(icon, LinearLayout.LayoutParams(VoxUi.dp(context, 18f), VoxUi.dp(context, 18f)))
            addView(textView, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { marginStart = VoxUi.dp(context, 7f) })
            setOnClickListener { onClick() }
        }
        return Triple(icon, textView, chip)
    }

    private fun cardSpacingParams(): LinearLayout.LayoutParams {
        return LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            bottomMargin = VoxUi.dp(context, 14f)
        }
    }

    private fun chipParams(first: Boolean = false): LinearLayout.LayoutParams {
        return LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            VoxUi.dp(context, 48f)
        ).apply {
            if (!first) marginStart = VoxUi.dp(context, 8f)
        }
    }

    private class StatusRowHolder(
        val card: LinearLayout,
        private val dot: View,
        private val badge: StatusBadgeView
    ) {
        fun setStatus(text: String, tone: BadgeTone) {
            val dotColor = when (tone) {
                BadgeTone.GREEN -> VoxColors.EmeraldGreen
                BadgeTone.BLUE -> VoxColors.RoyalBlue
                BadgeTone.AMBER -> VoxColors.Amber
                BadgeTone.RED -> VoxColors.CoralRed
            }
            dot.background = VoxUi.circleBox(dotColor)
            badge.setStatus(text, tone)
        }
    }
}

internal class BoundedColumnLayout(
    context: Context,
    private val maxWidthPx: Int
) : LinearLayout(context) {
    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val measuredWidth = MeasureSpec.getSize(widthMeasureSpec)
        val constrainedSpec = if (maxWidthPx in 1 until measuredWidth) {
            MeasureSpec.makeMeasureSpec(maxWidthPx, MeasureSpec.getMode(widthMeasureSpec))
        } else {
            widthMeasureSpec
        }
        super.onMeasure(constrainedSpec, heightMeasureSpec)
    }
}
