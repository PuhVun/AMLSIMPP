package amlsim;

import amlsim.model.aml.AMLTypology;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit tests verifying that FanInTypology, FanOutTypology, and CycleTypology
 * preserve their configured [startStep, endStep] temporal windows and remain
 * reproducible under a fixed random seed.
 */
public class TemporalPlacementTests {

    private AMLSim sim;

    @BeforeEach
    void setUp() throws Exception {
        initSimulator(0L);
    }

    private AMLSim initSimulator(long seed) throws Exception {
        Field simPropField = AMLSim.class.getDeclaredField("simProp");
        simPropField.setAccessible(true);
        simPropField.set(null, new SimProperties("conf.json"));

        Field numStepsField = AMLSim.class.getDeclaredField("numOfSteps");
        numStepsField.setAccessible(true);
        numStepsField.set(null, 720L);

        Field randField = AMLSim.class.getDeclaredField("rand");
        randField.setAccessible(true);
        randField.set(null, new Random(seed));

        Constructor<AMLSim> ctor = AMLSim.class.getDeclaredConstructor(long.class);
        ctor.setAccessible(true);
        sim = ctor.newInstance(seed);
        return sim;
    }

    private Alert buildAlert(int modelID, int startStep, int endStep, int scheduleID, int numMembers) {
        AMLTypology model = AMLTypology.createTypology(modelID, 100.0, 200.0, startStep, endStep);
        Alert alert = new Alert(1L, model, sim);
        Random acctRand = new Random(42L);
        for (int i = 0; i < numMembers; i++) {
            Account acct = new Account("A" + i, 10, 50000.0f, "bank", acctRand);
            acct.setSAR(true);
            alert.addMember(acct);
            if (i == 0) {
                alert.setMainAccount(acct);
            }
        }
        model.setParameters(scheduleID);
        return alert;
    }

    private long[] getScheduledSteps(AMLTypology model) throws Exception {
        Field stepsField = model.getClass().getDeclaredField("steps");
        stepsField.setAccessible(true);
        return (long[]) stepsField.get(model);
    }

    private void assertAllStepsWithinWindow(int modelID, int scheduleID, int winStart, int winEnd, int numMembers)
            throws Exception {
        Alert alert = buildAlert(modelID, winStart, winEnd, scheduleID, numMembers);
        AMLTypology model = alert.getModel();
        long[] steps = getScheduledSteps(model);
        assertTrue(steps.length > 0, "Expected at least one scheduled step");
        for (long s : steps) {
            assertTrue(s >= winStart && s <= winEnd,
                    String.format("Model %d schedule %d produced step %d outside [%d, %d]",
                            modelID, scheduleID, s, winStart, winEnd));
            assertTrue(model.isValidStep(s),
                    String.format("Model %d schedule %d step %d failed isValidStep()",
                            modelID, scheduleID, s));
            assertTrue(s <= 690,
                    String.format("Step %d spilled into reserved observation period (691-720)", s));
        }
    }

    @Test
    void testEarlyMiddleLateWindowsAcrossTypologies() throws Exception {
        int[][] windows = {
                {10, 30},     // Early (within 1-230)
                {250, 270},   // Middle (within 231-460)
                {660, 680}    // Late (within 461-690)
        };
        int[] modelIDs = {1, 2, 3}; // 1=FanOut, 2=FanIn, 3=Cycle
        int[] scheduleIDs = {0, 1, 2}; // FIXED_INTERVAL, RANDOM_INTERVAL, UNORDERED/FIXED_INTERVAL(FanIn)

        for (int modelID : modelIDs) {
            for (int scheduleID : scheduleIDs) {
                for (int[] w : windows) {
                    assertAllStepsWithinWindow(modelID, scheduleID, w[0], w[1], 6);
                }
            }
        }
    }

    @Test
    void testFanInAndFanOutWhenMembersExceedRange() throws Exception {
        // 10 members (9 transactions) in a 3-step late window [680, 682]
        assertAllStepsWithinWindow(1, 0, 680, 682, 10);
        assertAllStepsWithinWindow(2, 2, 680, 682, 10);
        assertAllStepsWithinWindow(3, 0, 680, 682, 10);
    }

    @Test
    void testSameSeedReproducibility() throws Exception {
        List<long[]> run1 = new ArrayList<>();
        initSimulator(12345L);
        run1.add(getScheduledSteps(buildAlert(1, 461, 480, 2, 7).getModel()));
        run1.add(getScheduledSteps(buildAlert(2, 231, 250, 2, 7).getModel()));
        run1.add(getScheduledSteps(buildAlert(3, 500, 520, 2, 6).getModel()));

        List<long[]> run2 = new ArrayList<>();
        initSimulator(12345L);
        run2.add(getScheduledSteps(buildAlert(1, 461, 480, 2, 7).getModel()));
        run2.add(getScheduledSteps(buildAlert(2, 231, 250, 2, 7).getModel()));
        run2.add(getScheduledSteps(buildAlert(3, 500, 520, 2, 6).getModel()));

        for (int i = 0; i < run1.size(); i++) {
            assertArrayEquals(run1.get(i), run2.get(i),
                    "Schedule mismatch for typology index " + i + " under identical seed");
        }
    }
}
