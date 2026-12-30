package com.vox.assistant.ol

import android.content.Context
import android.content.ContextWrapper
import android.content.SharedPreferences
import android.content.pm.PackageManager
import com.vox.assistant.ol.security.AppIdentity
import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * Pure-JVM Android [ContextWrapper] stub for unit tests after third-party
 * Robolectric / androidx.test dependencies were removed.
 */
class TestJvmContext(
    private val rootDir: File,
    private val micPermissionGranted: Boolean = false
) : ContextWrapper(null) {

    private val prefsCache = ConcurrentHashMap<String, InMemorySharedPreferences>()

    override fun getApplicationContext(): Context = this

    override fun getPackageName(): String = AppIdentity.APPLICATION_ID

    override fun getFilesDir(): File = File(rootDir, "files").apply { mkdirs() }

    override fun getNoBackupFilesDir(): File = File(rootDir, "no_backup").apply { mkdirs() }

    override fun checkSelfPermission(permission: String): Int {
        return if (permission == android.Manifest.permission.RECORD_AUDIO && micPermissionGranted) {
            PackageManager.PERMISSION_GRANTED
        } else {
            PackageManager.PERMISSION_DENIED
        }
    }

    override fun getSystemServiceName(serviceClass: Class<*>): String = serviceClass.name

    override fun getSystemService(name: String): Any? = null

    override fun getSharedPreferences(name: String, mode: Int): SharedPreferences {
        return prefsCache.getOrPut(name) { InMemorySharedPreferences() }
    }

    private class InMemorySharedPreferences : SharedPreferences {
        private val data = ConcurrentHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = HashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            (data[key] as? String) ?: defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            (data[key] as? MutableSet<String>) ?: defValues
        override fun getInt(key: String?, defValue: Int): Int =
            (data[key] as? Int) ?: defValue
        override fun getLong(key: String?, defValue: Long): Long =
            (data[key] as? Long) ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            (data[key] as? Float) ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            (data[key] as? Boolean) ?: defValue
        override fun contains(key: String?): Boolean = key != null && data.containsKey(key)

        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = HashMap<String, Any?>()
            private var clearAll = false

            override fun putString(key: String?, value: String?) = apply {
                if (key != null) pending[key] = value
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = apply {
                if (key != null) pending[key] = values?.toMutableSet()
            }
            override fun putInt(key: String?, value: Int) = apply {
                if (key != null) pending[key] = value
            }
            override fun putLong(key: String?, value: Long) = apply {
                if (key != null) pending[key] = value
            }
            override fun putFloat(key: String?, value: Float) = apply {
                if (key != null) pending[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean) = apply {
                if (key != null) pending[key] = value
            }
            override fun remove(key: String?) = apply {
                if (key != null) pending[key] = REMOVE_SENTINEL
            }
            override fun clear() = apply { clearAll = true }

            override fun commit(): Boolean {
                apply()
                return true
            }

            override fun apply() {
                if (clearAll) data.clear()
                for ((k, v) in pending) {
                    if (v === REMOVE_SENTINEL) data.remove(k) else data[k] = v
                }
            }
        }

        override fun registerOnSharedPreferenceChangeListener(
            listener: SharedPreferences.OnSharedPreferenceChangeListener?
        ) {}

        override fun unregisterOnSharedPreferenceChangeListener(
            listener: SharedPreferences.OnSharedPreferenceChangeListener?
        ) {}

        private companion object {
            val REMOVE_SENTINEL = Any()
        }
    }
}
