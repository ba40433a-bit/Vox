package com.vox.assistant.ol

import android.app.Activity
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.view.View
import android.view.WindowInsetsController
import android.view.WindowManager
import android.window.OnBackInvokedCallback
import android.window.OnBackInvokedDispatcher
import com.vox.assistant.ol.ui.VoxCommandController
import com.vox.assistant.ol.ui.VoxScreen
import com.vox.assistant.ol.ui.VoxViewModel

class MainActivity : Activity() {

    private lateinit var viewModel: VoxViewModel
    private lateinit var controller: VoxCommandController
    private var backCallback: OnBackInvokedCallback? = null
    private var backCallbackRegistered = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        viewModel = VoxViewModel(application)
        controller = VoxCommandController(
            activity = this,
            viewModel = viewModel,
            onScreenChanged = { screen -> updateBackCallbackRegistration(screen) }
        )
        setContentView(controller.rootView)
        configureEdgeToEdge()
        updateBackCallbackRegistration(controller.getCurrentScreen())
    }

    override fun onResume() {
        super.onResume()
        viewModel.refreshCapabilities()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        controller.onPermissionsResult(requestCode, permissions, grantResults)
    }

    @Deprecated("Required for API 24-32 back navigation")
    override fun onBackPressed() {
        if (controller.handleBack()) {
            return
        }
        @Suppress("DEPRECATION")
        super.onBackPressed()
    }

    override fun onDestroy() {
        unregisterBackCallback()
        controller.destroy()
        viewModel.onCleared()
        super.onDestroy()
    }

    private fun updateBackCallbackRegistration(screen: VoxScreen) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return
        if (screen == VoxScreen.SETTINGS) {
            if (!backCallbackRegistered) {
                val callback = OnBackInvokedCallback {
                    controller.handleBack()
                }
                backCallback = callback
                onBackInvokedDispatcher.registerOnBackInvokedCallback(
                    OnBackInvokedDispatcher.PRIORITY_DEFAULT,
                    callback
                )
                backCallbackRegistered = true
            }
        } else {
            unregisterBackCallback()
        }
    }

    private fun unregisterBackCallback() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && backCallbackRegistered) {
            backCallback?.let {
                try {
                    onBackInvokedDispatcher.unregisterOnBackInvokedCallback(it)
                } catch (_: Exception) {
                }
            }
            backCallback = null
            backCallbackRegistered = false
        }
    }

    private fun configureEdgeToEdge() {
        if (Build.VERSION.SDK_INT < 35) {
            window.addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS)
            @Suppress("DEPRECATION")
            window.statusBarColor = Color.TRANSPARENT
            @Suppress("DEPRECATION")
            window.navigationBarColor = Color.TRANSPARENT
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            if (Build.VERSION.SDK_INT < 35) {
                @Suppress("DEPRECATION")
                window.setDecorFitsSystemWindows(false)
            }
            val insetsController = window.decorView.windowInsetsController ?: window.insetsController
            insetsController?.setSystemBarsAppearance(
                WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                    WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS,
                WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                    WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            )
            controller.rootView.requestApplyInsets()
        } else {
            @Suppress("DEPRECATION")
            var flags = View.SYSTEM_UI_FLAG_LAYOUT_STABLE or
                View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or
                View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION or
                View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                @Suppress("DEPRECATION")
                flags = flags or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
            }
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = flags
        }
    }
}
