package {
    import flash.display.MovieClip;
    import flash.events.Event;
    import flash.events.TimerEvent;
    import flash.utils.Dictionary;
    import flash.utils.Timer;

    public class Test extends MovieClip {
        private var seen:Dictionary = new Dictionary(true);
        private var timer:Timer = new Timer(10000);
        private var held:ReplayEffect;
        private var frame:int = 0;

        public function Test() {
            addEventListener(Event.ENTER_FRAME, step);
        }

        private function detach(kind:String):ReplayEffect {
            var clip:ReplayEffect = new ReplayEffect();
            addChild(clip);
            seen[clip] = kind;
            removeChild(clip);
            return clip;
        }

        private function install():void {
            var selfListener:ReplayEffect = detach("broadcast");
            selfListener.addEventListener(Event.ENTER_FRAME, selfListener.onEvent);
            detach("orphan");
            var weak:ReplayEffect = detach("timerWeak");
            timer.addEventListener(TimerEvent.TIMER, weak.onEvent, false, 0, true);
            var strong:ReplayEffect = detach("timerStrong");
            timer.addEventListener(TimerEvent.TIMER, strong.onEvent);
            held = detach("held");
            timer.addEventListener(TimerEvent.TIMER, held.onEvent, false, 0, true);
            timer.start();
        }

        private function step(event:Event):void {
            if (++frame == 1) {
                install();
            } else if (frame == 7 || frame == 12) {
                var kinds:Array = [];
                for each (var kind:String in seen) kinds.push(kind);
                trace("live", kinds.sort().join(","));
                ReplayEffect.calls = 0;
                timer.dispatchEvent(new TimerEvent(TimerEvent.TIMER));
                trace("running", timer.running, "callbacks", ReplayEffect.calls);
                if (frame == 7) held = null;
                else timer.stop();
            }
        }
    }
}

import flash.display.MovieClip;
import flash.events.Event;

class ReplayEffect extends MovieClip {
    public static var calls:int;
    public function onEvent(event:Event):void { ++calls; }
}
