package com.vox.assistant.ol.data

import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.atomic.AtomicReference

/**
 * Pure Kotlin observable state holder replacing third-party coroutine flows.
 */
interface VoxState<T> {
    val value: T
    fun observe(notifyImmediately: Boolean = true, observer: (T) -> Unit): () -> Unit
}

class MutableVoxState<T>(initialValue: T) : VoxState<T> {
    private val ref = AtomicReference(initialValue)
    private val observers = CopyOnWriteArraySet<(T) -> Unit>()

    override var value: T
        get() = ref.get()
        set(newValue) {
            val previous = ref.getAndSet(newValue)
            if (previous != newValue) {
                for (observer in observers) {
                    observer(newValue)
                }
            }
        }

    fun forceNotify() {
        val current = ref.get()
        for (observer in observers) {
            observer(current)
        }
    }

    override fun observe(notifyImmediately: Boolean, observer: (T) -> Unit): () -> Unit {
        observers.add(observer)
        if (notifyImmediately) {
            observer(ref.get())
        }
        return { observers.remove(observer) }
    }

    fun asVoxState(): VoxState<T> = this
}
