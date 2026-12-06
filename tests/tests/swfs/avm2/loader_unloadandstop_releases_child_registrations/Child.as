package {
    import flash.display.MovieClip;
    import flash.display.Stage;
    import flash.events.Event;
    import flash.events.TimerEvent;
    import flash.utils.Timer;

    public class Child extends MovieClip {
        public var clock:Timer;
        private var nameOnStage:String;
        public function arm(s:Stage, mode:String):void {
            stop();
            if (mode == "stage" || mode == "both" || mode == "unload") {
                nameOnStage = "probe-" + mode;
                s.addEventListener(nameOnStage, onStage);
            }
            if (mode == "timer" || mode == "both" || mode == "unload") {
                clock = new Timer(1000);
                clock.addEventListener(TimerEvent.TIMER, tick);
                clock.start();
            }
        }
        private function onStage(e:Event):void {}
        private function tick(e:TimerEvent):void {}
        public function cleanup(s:Stage):void {
            if (nameOnStage != null) s.removeEventListener(nameOnStage, onStage);
            if (clock != null) clock.stop();
        }
    }
}
